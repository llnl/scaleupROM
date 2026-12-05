// Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#include "nlelast_solver.hpp"
#include "input_parser.hpp"
#include "linalg_utils.hpp"
#include "etc.hpp"

using namespace std;
using namespace mfem;

/* NLElastOperator */

NLElastOperator::NLElastOperator(const int height_, const int width_, Array<NonlinearForm *> &hs_, InterfaceForm *nl_itf_,
                                 Array<int> &u_offsets_, const bool direct_solve_)
   : Operator(height_, width_), hs(hs_), nl_itf(nl_itf_),
     u_offsets(u_offsets_), direct_solve(direct_solve_)
{
   // TODO: this needs to be changed for parallel implementation.
   sys_glob_size = height;
   sys_row_starts[0] = 0;
   sys_row_starts[1] = height;

   Hop = new BlockOperator(u_offsets);
   for (int m = 0; m < hs_.Size(); m++)
   {
      assert(hs_[m]);
      Hop->SetDiagonalBlock(m, hs_[m]);
   }

   hs_mats.SetSize(hs.Size(), hs.Size());
   hs_mats = NULL;
}

NLElastOperator::~NLElastOperator()
{
   delete Hop;
   delete hs_jac;
   delete mono_jac;
   delete jac_hypre;
}

void NLElastOperator::Mult(const Vector &x, Vector &y) const
{
   y = 0.0;
   Hop->Mult(x, y);
   if (nl_itf) nl_itf->InterfaceAddMult(x, y);
}

Operator& NLElastOperator::GetGradient(const Vector &x) const
{
   delete hs_jac;
   delete jac_hypre;
   delete mono_jac;
   mono_jac = NULL;

   hs_jac = new BlockMatrix(u_offsets);
   for (int i = 0; i < hs.Size(); i++)
      for (int j = 0; j < hs.Size(); j++)
      {
         if (i == j)
         {
            x_u.MakeRef(const_cast<Vector &>(x), u_offsets[i], u_offsets[i+1] - u_offsets[i]);
            hs_mats(i, j) = dynamic_cast<SparseMatrix *>(&hs[i]->GetGradient(x_u));
         }
         else
         {
            delete hs_mats(i, j);
            hs_mats(i, j) = new SparseMatrix(u_offsets[i+1] - u_offsets[i], u_offsets[j+1] - u_offsets[j]);
         }
      }

   x_u.MakeRef(const_cast<Vector &>(x), 0, u_offsets.Last());
   if (nl_itf) nl_itf->InterfaceGetGradient(x_u, hs_mats);

   for (int i = 0; i < hs.Size(); i++)
      for (int j = 0; j < hs.Size(); j++)
      {
         hs_mats(i, j)->Finalize();
         hs_jac->SetBlock(i, j, hs_mats(i, j));
      }

   mono_jac = hs_jac->CreateMonolithic();

   if (direct_solve)
   {
      jac_hypre = new HypreParMatrix(MPI_COMM_SELF, sys_glob_size, sys_row_starts, mono_jac);
      return *jac_hypre;
   }
   else
      return *mono_jac;
}

/* NLElastSolver */

NLElastSolver::NLElastSolver(DGHyperelasticModel *_model)
   : MultiBlockSolver()
{
   alpha = 0.0; // Only allow IIPG
   kappa = config.GetOption<double>("discretization/interface/kappa", (order + 1) * (order + 1));
   nonlinear_mode = true;

   var_names = GetVariableNames();
   num_var = var_names.size();

   model = _model;
   if (!model)
   {
      const std::string mat = config.GetOption<std::string>("material/model", "neohookean");
      const double mu = config.GetOption<double>("material/mu", 1.0);
      const double K = config.GetOption<double>("material/K", 1.0);
      if (mat == "neohookean")
         model = new NeoHookeanHypModel(mu, K);
      else if (mat == "linear")
         model = new LinElastMaterialModel(mu, K);
      else
         mfem_error("NLElastSolver - unknown material model!\n");
      own_model = true;
   }

   // solution dimension is determined by initialization.
   udim = dim;
   vdim.SetSize(num_var);
   vdim = dim;

   // Set up FE collection/spaces.
   fec.SetSize(num_var);
   if (full_dg)
   {
      fec = new DG_FECollection(order, dim, BasisType::GaussLobatto);
   }
   else
   {
      fec = new H1_FECollection(order, dim);
   }

   fes.SetSize(numSub);
   for (int m = 0; m < numSub; m++)
   {
      fes[m] = new FiniteElementSpace(meshes[m], fec[0], udim);
   }
}

NLElastSolver::~NLElastSolver()
{
   delete a_itf;

   DeletePointers(bs);
   DeletePointers(as);

   delete init_x;
   if (own_model) delete model;
}

void NLElastSolver::SetupIC(std::function<void(const Vector &, double, Vector &)> F)
{
   init_x = new VectorFunctionCoefficient(dim, F);
   for (int m = 0; m < numSub; m++)
   {
      assert(us[m]);
      us[m]->ProjectCoefficient(*init_x);
   }
}

void NLElastSolver::SetupBCVariables()
{
   MultiBlockSolver::SetupBCVariables();
   bdr_coeffs.SetSize(numBdr);
   bdr_coeffs = NULL;
}

void NLElastSolver::InitVariables()
{
   // number of blocks = solution dimension * number of subdomain;
   block_offsets.SetSize(udim * numSub + 1);
   var_offsets.SetSize(numSub + 1);
   num_vdofs.SetSize(numSub);
   block_offsets[0] = 0;
   var_offsets[0] = 0;
   for (int i = 0; i < numSub; i++)
   {
      var_offsets[i + 1] = fes[i]->GetTrueVSize();
      num_vdofs[i] = fes[i]->GetTrueVSize();
      for (int d = 0; d < udim; d++)
      {
         block_offsets[d + i * udim + 1] = fes[i]->GetNDofs();
      }
   }
   block_offsets.PartialSum();
   var_offsets.PartialSum();
   domain_offsets = var_offsets;

   SetupBCVariables();

   // Set up solution/rhs variables/
   U = new BlockVector(var_offsets);
   RHS = new BlockVector(var_offsets);
   /*
      Note: for compatibility with ROM, it's better to split with domain_offsets.
      For vector-component operations, can set up a view BlockVector like below:

         BlockVector *U_blocks = new BlockVector(U->GetData(), block_offsets);

      U_blocks does not own the data.
      These are system-specific, therefore not defining it now.
   */
   us.SetSize(numSub);
   for (int m = 0; m < numSub; m++)
   {
      us[m] = new GridFunction(fes[m], U->GetBlock(m), 0);

      // The initial guess is the undeformed configuration.
      meshes[m]->GetNodes(*us[m]);
      us[m]->SetTrueVector();
   }
}

void NLElastSolver::BuildOperators()
{
   BuildRHSOperators();
   BuildDomainOperators();
}

bool NLElastSolver::BCExistsOnBdr(const int &global_battr_idx)
{
   assert((global_battr_idx >= 0) && (global_battr_idx < global_bdr_attributes.Size()));
   assert(bdr_coeffs.Size() == global_bdr_attributes.Size());
   return (bdr_coeffs[global_battr_idx]);
}

void NLElastSolver::BuildRHSOperators()
{
   bs.SetSize(numSub);
   for (int m = 0; m < numSub; m++)
   {
      bs[m] = new LinearForm(fes[m], RHS->GetBlock(m).GetData());
      for (int r = 0; r < rhs_coeffs.Size(); r++)
      {
         bs[m]->AddDomainIntegrator(new VectorDomainLFIntegrator(*rhs_coeffs[r]));
      }
   }
}

void NLElastSolver::SetupRHSBCOperators()
{
   assert(bs.Size() == numSub);
   for (int m = 0; m < numSub; m++)
   {
      assert(bs[m]);
      for (int b = 0; b < global_bdr_attributes.Size(); b++)
      {
         int idx = meshes[m]->bdr_attributes.Find(global_bdr_attributes[b]);
         if (idx < 0)
            continue;

         if (!BCExistsOnBdr(b))
            continue;

         switch (bdr_type[b])
         {
            case BoundaryType::DIRICHLET:
               // Dirichlet data is in DGHyperelasticNLFIntegrator.
               break;
            case BoundaryType::NEUMANN:
               bs[m]->AddBdrFaceIntegrator(new VectorBoundaryLFIntegrator(*bdr_coeffs[b]), *bdr_markers[b]);
               break;
            default:
               printf("NLElastSolver::SetupRHSBCOperators - ");
               printf("boundary attribute %d has a non-zero function, but does not have boundary type. will not be enforced.",
                      global_bdr_attributes[b]);
               break;
         }
      }
   }
}

void NLElastSolver::BuildDomainOperators()
{
   as.SetSize(numSub);

   for (int m = 0; m < numSub; m++)
   {
      as[m] = new NonlinearForm(fes[m]);
      as[m]->AddDomainIntegrator(new HyperelasticNLFIntegratorHR(model));

      if (full_dg)
      {
         as[m]->AddInteriorFaceIntegrator(
             new DGHyperelasticNLFIntegrator(model, alpha, kappa));
      }
   }

   a_itf = new InterfaceForm(meshes, fes, topol_handler);
   a_itf->AddInterfaceIntegrator(new InterfaceDGHyperelasticNLFIntegrator(model, alpha, kappa));
}

void NLElastSolver::Assemble()
{
   AssembleRHS();
}

void NLElastSolver::AssembleRHS()
{
   MFEM_ASSERT(bs.Size() == numSub, "LinearForm bs != numSub.\n");
   for (int m = 0; m < numSub; m++)
   {
      MFEM_ASSERT(bs[m], "LinearForm or BilinearForm pointer of a subdomain is not associated!\n");
      bs[m]->Assemble();
   }

   for (int m = 0; m < numSub; m++)
      // Do we really need SyncAliasMemory?
      bs[m]->SyncAliasMemory(*RHS); // Synchronize with block vector RHS. What is different from SyncMemory?
}

void NLElastSolver::AssembleOperator()
{
   // The nonlinear operator is evaluated in the Newton solver.
}

void NLElastSolver::AssembleInterfaceMatrices()
{
   mfem_error("NLElastSolver::AssembleInterfaceMatrices is not needed for the nonlinear operator!\n");
}

bool NLElastSolver::Solve(SampleGenerator *sample_generator)
{
   int maxIter = config.GetOption<int>("solver/max_iter", 100);
   double rtol = config.GetOption<double>("solver/relative_tolerance", 1.e-10);
   double atol = config.GetOption<double>("solver/absolute_tolerance", 1.e-10);
   int print_level = config.GetOption<int>("solver/print_level", 0);

   int jac_maxIter = config.GetOption<int>("solver/jacobian/max_iter", 10000);
   double jac_rtol = config.GetOption<double>("solver/jacobian/relative_tolerance", 1.e-10);
   double jac_atol = config.GetOption<double>("solver/jacobian/absolute_tolerance", 1.e-10);
   int jac_print_level = config.GetOption<int>("solver/jacobian/print_level", -1);

   // Newton has no line search, so the load is applied in steps.
   const int nsteps = config.GetOption<int>("solver/load_steps", 1);

   // Start from the undeformed configuration, U may hold a ROM solution.
   if (init_x)
      for (int m = 0; m < numSub; m++)
         us[m]->ProjectCoefficient(*init_x);

   const int hw = U->Size();
   NLElastOperator oper(hw, hw, as, a_itf, var_offsets, direct_solve);

   Solver *J_solver = NULL;
   if (direct_solve)
   {
      MUMPSSolver *mumps = new MUMPSSolver(MPI_COMM_SELF);
      mumps->SetMatrixSymType(MUMPSSolver::MatType::UNSYMMETRIC);
      mumps->SetPrintLevel(jac_print_level);
      J_solver = mumps;
   }
   else
   {
      GMRESSolver *J_gmres = new GMRESSolver;
      J_gmres->SetAbsTol(jac_atol);
      J_gmres->SetRelTol(jac_rtol);
      J_gmres->SetMaxIter(jac_maxIter);
      J_gmres->SetPrintLevel(jac_print_level);
      J_solver = J_gmres;
   }

   NewtonSolver newton_solver;
   newton_solver.SetSolver(*J_solver);
   newton_solver.SetOperator(oper);
   newton_solver.SetPrintLevel(print_level); // print Newton iterations
   newton_solver.SetRelTol(rtol);
   newton_solver.SetAbsTol(atol);
   newton_solver.SetMaxIter(maxIter);

   // The undeformed configuration is also a snapshot.
   if (sample_generator)
      SaveSnapshots(sample_generator);

   bool converged = true;
   for (int step = 1; step <= nsteps; step++)
   {
      const double t = double(step) / nsteps;
      SetLoadFactor(t);
      AssembleRHS();
      if (nsteps > 1 && print_level >= 0)
         printf("Load step %d/%d (t = %.3f)\n", step, nsteps, t);

      newton_solver.Mult(*RHS, *U);
      converged = newton_solver.GetConverged();
      if (!converged) break;

      if (sample_generator)
         SaveSnapshots(sample_generator);
   }

   delete J_solver;
   return converged;
}

void NLElastSolver::SetLoadFactor(const double t)
{
   for (int b = 0; b < bdr_coeffs.Size(); b++)
      if (bdr_coeffs[b]) bdr_coeffs[b]->SetTime(t);
   for (int r = 0; r < rhs_coeffs.Size(); r++)
      rhs_coeffs[r]->SetTime(t);
}

void NLElastSolver::AddBCFunction(std::function<void(const Vector &, double, Vector &)> F, const int battr)
{
   assert(bdr_coeffs.Size() > 0);

   if (battr > 0)
   {
      int idx = global_bdr_attributes.Find(battr);
      if (idx < 0)
      {
         std::string msg = "battr " + std::to_string(battr) + " is not in global boundary attributes. skipping this boundary condition.\n";
         mfem_warning(msg.c_str());
         return;
      }
      bdr_coeffs[idx] = new VectorFunctionCoefficient(dim, F);
   }
   else
      for (int k = 0; k < bdr_coeffs.Size(); k++)
         bdr_coeffs[k] = new VectorFunctionCoefficient(dim, F);
}

void NLElastSolver::AddRHSFunction(std::function<void(const Vector &, double, Vector &)> F)
{
   rhs_coeffs.Append(new VectorFunctionCoefficient(dim, F));
}

void NLElastSolver::SetupBCOperators()
{
   SetupRHSBCOperators();
   SetupDomainBCOperators();
}

void NLElastSolver::SetupDomainBCOperators()
{
   MFEM_ASSERT(as.Size() == numSub, "NonlinearForm bs != numSub.\n");
   if (full_dg)
   {
      for (int m = 0; m < numSub; m++)
      {
         for (int b = 0; b < global_bdr_attributes.Size(); b++)
         {
            int idx = meshes[m]->bdr_attributes.Find(global_bdr_attributes[b]);
            if (idx < 0)
               continue;
            if (!BCExistsOnBdr(b))
               continue;

            if (bdr_type[b] == BoundaryType::DIRICHLET)
               as[m]->AddBdrFaceIntegrator(
                  new DGHyperelasticNLFIntegrator(model, alpha, kappa, bdr_coeffs[b]), *(bdr_markers[b]));
         }
      }
   }
}

bool NLElastSolver::SetParameterizedProblem(ParameterizedProblem *problem)
{
   /* set up boundary types */
   MultiBlockSolver::SetParameterizedProblem(problem);

   // Set materials, lambda or K and mu.
   Vector _x(1);
   model->SetMaterial((problem->general_scalar_ptr[0])(_x, 0.0),
                      (problem->general_scalar_ptr[1])(_x, 0.0));

   // Set BCs, the switch on BC type is done inside SetupRHSBCOperators
   for (int b = 0; b < problem->battr.Size(); b++)
   {
      /* The solution is the deformed position, so a zero Dirichlet bc is not supported. */
      assert(problem->bdr_type[b] != BoundaryType::ZERO);

      /* Dirichlet bc requires a function specified. */
      if (problem->bdr_type[b] == BoundaryType::DIRICHLET)
         assert(problem->vector_bdr_ptr[b]);

      /* Neumann bc does not require a function specified for zero */
      if (problem->vector_bdr_ptr[b])
         AddBCFunction(*(problem->vector_bdr_ptr[b]), problem->battr[b]);
   }

   /*
      for all undefined boundary attributes,
      set homogeneous Neumann condition.
   */
   for (int k = 0; k < bdr_type.Size(); k++)
   {
      if (bdr_type[k] == BoundaryType::NUM_BDR_TYPE)
         bdr_type[k] = BoundaryType::NEUMANN;
   }

   // Set RHS
   if (problem->vector_rhs_ptr != NULL)
   {
      AddRHSFunction(*(problem->vector_rhs_ptr));
   }

   // Add initial condition
   if (problem->general_vector_ptr[0] != NULL)
   {
      SetupIC(*(problem->general_vector_ptr[0]));
   }

   // NLElastSolver does not fail in SetParameterizedProblem.
   return true;
}

void NLElastSolver::ProjectOperatorOnReducedBasis()
{
   mfem_error("NLElastSolver::ProjectOperatorOnReducedBasis is not implemented yet!\n");
}

void NLElastSolver::BuildCompROMLinElems()
{
   mfem_error("NLElastSolver::BuildCompROMLinElems is not implemented yet!\n");
}

void NLElastSolver::BuildBdrROMLinElems()
{
   mfem_error("NLElastSolver::BuildBdrROMLinElems is not implemented yet!\n");
}

void NLElastSolver::BuildItfaceROMLinElems()
{
   mfem_error("NLElastSolver::BuildItfaceROMLinElems is not implemented yet!\n");
}
