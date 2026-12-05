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

/* NLElastEQPROM */

NLElastEQPROM::NLElastEQPROM(ROMHandlerBase *rom_handler, Array<ROMNonlinearForm *> &hs_,
                             ROMInterfaceForm *itf_, const bool direct_solve_)
   : Operator(rom_handler->GetOperator()->Height(), rom_handler->GetOperator()->Width()),
     hs(hs_), itf(itf_), numSub(hs_.Size()),
     block_offsets(*rom_handler->GetBlockOffsets()), direct_solve(direct_solve_)
{
   assert(block_offsets.Size() == numSub + 1);

   // TODO: this needs to be changed for parallel implementation.
   sys_glob_size = height;
   sys_row_starts[0] = 0;
   sys_row_starts[1] = height;

   block_idxs.SetSize(numSub);
   for (int m = 0; m < numSub; m++)
   {
      block_idxs[m] = new Array<int>(block_offsets[m+1] - block_offsets[m]);
      for (int k = 0, idx = block_offsets[m]; k < block_idxs[m]->Size(); k++, idx++)
         (*block_idxs[m])[k] = idx;
   }
}

NLElastEQPROM::~NLElastEQPROM()
{
   DeletePointers(block_idxs);
   delete jac_mono;
   delete jac_hypre;
}

void NLElastEQPROM::Mult(const Vector &x, Vector &y) const
{
   y = 0.0;
   for (int m = 0; m < numSub; m++)
   {
      x_comp.MakeRef(const_cast<Vector &>(x), block_offsets[m], block_offsets[m+1] - block_offsets[m]);
      y_comp.MakeRef(y, block_offsets[m], block_offsets[m+1] - block_offsets[m]);
      hs[m]->AddMult(x_comp, y_comp);
   }

   if (itf) itf->InterfaceAddMult(x, y);
}

Operator& NLElastEQPROM::GetGradient(const Vector &x) const
{
   delete jac_mono;
   delete jac_hypre;
   jac_mono = new SparseMatrix(height, width);
   jac_hypre = NULL;

   if (itf)
   {
      Array2D<SparseMatrix *> mats(numSub, numSub);
      for (int i = 0; i < numSub; i++)
         for (int j = 0; j < numSub; j++)
            mats(i, j) = new SparseMatrix(block_offsets[i+1] - block_offsets[i],
                                          block_offsets[j+1] - block_offsets[j]);

      itf->InterfaceGetGradient(x, mats);

      DenseMatrix dmat;
      for (int i = 0; i < numSub; i++)
         for (int j = 0; j < numSub; j++)
         {
            mats(i, j)->Finalize();
            mats(i, j)->ToDenseMatrix(dmat);
            jac_mono->AddSubMatrix(*block_idxs[i], *block_idxs[j], dmat);
         }
      DeletePointers(mats);
   }

   DenseMatrix *jac_comp;
   for (int m = 0; m < numSub; m++)
   {
      x_comp.MakeRef(const_cast<Vector &>(x), block_offsets[m], block_offsets[m+1] - block_offsets[m]);

      // NOTE: jac_comp is owned by hs[m].
      jac_comp = dynamic_cast<DenseMatrix *>(&hs[m]->GetGradient(x_comp));
      jac_mono->AddSubMatrix(*block_idxs[m], *block_idxs[m], *jac_comp);
   }
   jac_mono->Finalize();

   if (direct_solve)
   {
      jac_hypre = new HypreParMatrix(MPI_COMM_SELF, sys_glob_size, sys_row_starts, jac_mono);
      return *jac_hypre;
   }
   else
      return *jac_mono;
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

// The operator is fully nonlinear, the zero blocks only set the ROM sizes.
static SparseMatrix* ZeroROMBlock(const int nrows, const int ncols)
{
   SparseMatrix *mat = new SparseMatrix(nrows, ncols);
   for (int i = 0; i < nrows; i++)
      for (int j = 0; j < ncols; j++)
         mat->Set(i, j, 0.0);
   mat->Finalize(0);
   return mat;
}

void NLElastSolver::BuildCompROMLinElems()
{
   assert(rom_handler->BasisLoaded());
   assert(rom_elems);

   DenseMatrix *basis;
   for (int c = 0; c < topol_handler->GetNumComponents(); c++)
   {
      rom_handler->GetReferenceBasis(c, basis);
      rom_elems->comp[c]->SetSize(1, 1);
      (*rom_elems->comp[c])(0, 0) = ZeroROMBlock(basis->NumCols(), basis->NumCols());
   }
}

void NLElastSolver::BuildBdrROMLinElems()
{
   assert(rom_handler->BasisLoaded());
   assert(rom_elems);

   DenseMatrix *basis;
   for (int c = 0; c < topol_handler->GetNumComponents(); c++)
   {
      Mesh *comp = topol_handler->GetComponentMesh(c);
      assert(rom_elems->bdr[c]->Size() == comp->bdr_attributes.Size());
      rom_handler->GetReferenceBasis(c, basis);

      MatrixBlocks *bdr_mat;
      for (int b = 0; b < comp->bdr_attributes.Size(); b++)
      {
         bdr_mat = (*rom_elems->bdr[c])[b];
         bdr_mat->SetSize(1, 1);
         (*bdr_mat)(0, 0) = ZeroROMBlock(basis->NumCols(), basis->NumCols());
      }
   }
}

void NLElastSolver::BuildItfaceROMLinElems()
{
   assert(topol_mode == TopologyHandlerMode::COMPONENT);
   assert(rom_handler->BasisLoaded());
   assert(rom_elems);

   const int num_ref_ports = topol_handler->GetNumRefPorts();
   for (int p = 0; p < num_ref_ports; p++)
   {
      assert(rom_elems->port[p]->nrows == 2);
      assert(rom_elems->port[p]->ncols == 2);

      int c1, c2;
      topol_handler->GetComponentPair(p, c1, c2);

      Array<int> c_idx(2);
      c_idx[0] = c1;
      c_idx[1] = c2;

      DenseMatrix *basis_i, *basis_j;
      for (int i = 0; i < 2; i++)
         for (int j = 0; j < 2; j++)
         {
            rom_handler->GetReferenceBasis(c_idx[i], basis_i);
            rom_handler->GetReferenceBasis(c_idx[j], basis_j);
            (*rom_elems->port[p])(i, j) = ZeroROMBlock(basis_i->NumCols(), basis_j->NumCols());
         }
   }  // for (int p = 0; p < num_ref_ports; p++)
}

void NLElastSolver::AssembleROMMat()
{
   const Array<int> *rom_block_offsets = rom_handler->GetBlockOffsets();
   BlockMatrix *romMat = new BlockMatrix(*rom_block_offsets);
   romMat->owns_blocks = true;

   MultiBlockSolver::AssembleROMMat(*romMat);

   romMat->Finalize();
   // The zero matrix cannot be factorized.
   rom_handler->SetRomMat(romMat, false);
}

void NLElastSolver::InitROMHandler()
{
   MultiBlockSolver::InitROMHandler();

   rom_handler->SetNonlinearMode(nonlinear_mode);
   if (rom_handler->GetNonlinearHandling() != NonlinearHandling::EQP)
      mfem_error("NLElastSolver::InitROMHandler - only EQP is supported!\n");

   subdomain_eqps.SetSize(numSub);
   subdomain_eqps = NULL;

   if (topol_mode == TopologyHandlerMode::COMPONENT)
      itf_eqp = new ROMInterfaceForm(meshes, fes, comp_fes, topol_handler);
}

void NLElastSolver::AllocateROMNlinElems()
{
   assert(topol_mode == TopologyHandlerMode::COMPONENT);
   assert(rom_handler->BasisLoaded());

   if (config.GetOption<bool>("model_reduction/eqp/precompute", false))
      mfem_error("NLElastSolver::AllocateROMNlinElems - precompute is not supported!\n");

   // Same order as the FOM domain integrator.
   const FiniteElement *fe = comp_fes[0]->GetFE(0);
   const int intorder = 2 * fe->GetOrder() + 3;
   ir_nl = &IntRules.Get(fe->GetGeomType(), intorder);
   ir_face = &IntRules.Get(topol_handler->GetComponentMesh(0)->GetFaceGeometry(0), intorder);

   const int num_comp = topol_handler->GetNumComponents();
   comp_eqps.SetSize(num_comp);
   comp_eqps = NULL;

   DenseMatrix *basis;
   HyperReductionIntegrator *nl_integ_tmp = NULL;
   for (int c = 0; c < num_comp; c++)
   {
      rom_handler->GetReferenceBasis(c, basis);

      comp_eqps[c] = new ROMNonlinearForm(basis->NumCols(), comp_fes[c]);

      nl_integ_tmp = new HyperelasticNLFIntegratorHR(model);
      nl_integ_tmp->SetIntRule(ir_nl);
      comp_eqps[c]->AddDomainIntegrator(nl_integ_tmp);

      if (full_dg)
      {
         nl_integ_tmp = new DGHyperelasticNLFIntegrator(model, alpha, kappa);
         nl_integ_tmp->SetIntRule(ir_face);
         comp_eqps[c]->AddInteriorFaceIntegrator(nl_integ_tmp);
      }

      /* boundary integrators, the Dirichlet data is set in AssembleROMNlinOper */
      Mesh *comp = topol_handler->GetComponentMesh(c);
      for (int b = 0; b < comp->bdr_attributes.Size(); b++)
      {
         Array<int> bdr_marker(comp->bdr_attributes.Max());
         bdr_marker = 0;
         bdr_marker[comp->bdr_attributes[b] - 1] = 1;

         nl_integ_tmp = new DGHyperelasticNLFIntegrator(model, alpha, kappa);
         nl_integ_tmp->SetIntRule(ir_face);
         comp_eqps[c]->AddBdrFaceIntegrator(nl_integ_tmp, bdr_marker);
      }

      comp_eqps[c]->SetBasis(*basis);
      comp_eqps[c]->SetPrecomputeMode(false);
   }  // for (int c = 0; c < num_comp; c++)

   /* allocate rom interface form */
   assert(itf_eqp);
   InterfaceNonlinearFormIntegrator *itf_integ = new InterfaceDGHyperelasticNLFIntegrator(model, alpha, kappa);
   itf_integ->SetIntRule(ir_face);
   itf_eqp->AddInterfaceIntegrator(itf_integ);

   for (int c = 0; c < num_comp; c++)
   {
      rom_handler->GetReferenceBasis(c, basis);
      itf_eqp->SetBasisAtComponent(c, *basis);
   }
   itf_eqp->UpdateBlockOffsets();
   itf_eqp->SetPrecomputeMode(false);
}

void NLElastSolver::TrainROMEQPElems(SampleGenerator *sample_generator)
{
   assert(topol_mode == TopologyHandlerMode::COMPONENT);

   assert(sample_generator);
   assert(rom_handler);
   assert(rom_handler->BasisLoaded());

   const int num_comp = topol_handler->GetNumComponents();
   assert(comp_eqps.Size() == num_comp);

   double eqp_tol = config.GetOption<double>("model_reduction/eqp/relative_tolerance", 1.0e-2);

   /* EQP NNLS for each reference ROM component */
   BasisTag basis_tag;
   for (int c = 0; c < num_comp; c++)
   {
      basis_tag = rom_handler->GetRefBasisTag(c);

      std::shared_ptr<const CAROM::Matrix> snapshots = sample_generator->LookUpSnapshot(basis_tag);
      comp_eqps[c]->TrainEQP(*snapshots, eqp_tol);
   }

   eqp_tol = config.GetOption<double>("model_reduction/eqp/interface/relative_tolerance", eqp_tol);

   /* EQP NNLS for interface ROM, for each reference port */
   for (int p = 0; p < topol_handler->GetNumRefPorts(); p++)
   {
      int c1, c2, a1, a2;
      topol_handler->GetRefPortInfo(p, c1, c2, a1, a2);

      PortTag tag = {.Mesh1 = topol_handler->GetComponentName(c1),
                     .Mesh2 = topol_handler->GetComponentName(c2),
                     .Attr1 = a1, .Attr2 = a2};

      /* Load snapshot matrices for the reference port */
      BasisTag basis_tag1 = rom_handler->GetRefBasisTag(c1);
      BasisTag basis_tag2 = rom_handler->GetRefBasisTag(c2);

      std::shared_ptr<const CAROM::Matrix> snapshots1 = sample_generator->LookUpSnapshot(basis_tag1);
      std::shared_ptr<const CAROM::Matrix> snapshots2;
      if (basis_tag1 == basis_tag2)
         snapshots2 = snapshots1;
      else
         snapshots2 = sample_generator->LookUpSnapshot(basis_tag2);

      /* Load column indices for the reference port */
      Array2D<int> *port_colidx = sample_generator->LookUpSnapshotPortColOffsets(tag);

      itf_eqp->TrainEQPForRefPort(p, *snapshots1, *snapshots2, *port_colidx, eqp_tol);
   }  // for (int p = 0; p < topol_handler->GetNumRefPorts(); p++)
}

void NLElastSolver::SaveROMNlinElems(const std::string &input_prefix)
{
   assert(topol_mode == TopologyHandlerMode::COMPONENT);

   /*
      TODO(kevin): this is a boilerplate for parallel POD/EQP training.
      Full parallelization will save EQ points/weights in a parallel way.
   */
   if (rank == 0)
   {
      std::string filename = input_prefix + ".eqp.h5";
      hid_t file_id;
      herr_t errf = 0;
      file_id = H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
      assert(file_id >= 0);

      hid_t grp_id;
      grp_id = H5Gcreate(file_id, "components", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      assert(grp_id >= 0);

      const int num_comp = topol_handler->GetNumComponents();
      assert(comp_eqps.Size() == num_comp);

      hdf5_utils::WriteAttribute(grp_id, "number_of_components", num_comp);

      std::string dset_name;
      for (int c = 0; c < num_comp; c++)
      {
         assert(comp_eqps[c]);
         dset_name = topol_handler->GetComponentName(c);

         comp_eqps[c]->SaveEQPForIntegrator(IntegratorType::DOMAIN, 0, grp_id, dset_name + "_integ0");
         if (full_dg)
            comp_eqps[c]->SaveEQPForIntegrator(IntegratorType::INTERIORFACE, 0, grp_id, dset_name + "_integ1");

         Mesh *comp = topol_handler->GetComponentMesh(c);
         for (int b = 0; b < comp->bdr_attributes.Size(); b++)
            comp_eqps[c]->SaveEQPForIntegrator(IntegratorType::BDRFACE, b, grp_id,
                                               dset_name + "_bdr" + std::to_string(b));
      }  // for (int c = 0; c < num_comp; c++)

      errf = H5Gclose(grp_id);
      assert(errf >= 0);

      itf_eqp->SaveEQPForIntegrator(0, file_id, "interface_integ0");

      errf = H5Fclose(file_id);
      assert(errf >= 0);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   return;
}

void NLElastSolver::LoadROMNlinElems(const std::string &input_prefix)
{
   assert(topol_mode == TopologyHandlerMode::COMPONENT);
   assert(rom_handler->BasisLoaded());

   std::string filename = input_prefix + ".eqp.h5";
   hid_t file_id;
   herr_t errf = 0;
   file_id = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
   assert(file_id >= 0);

   hid_t grp_id;
   grp_id = H5Gopen2(file_id, "components", H5P_DEFAULT);
   assert(grp_id >= 0);

   int num_comp;
   hdf5_utils::ReadAttribute(grp_id, "number_of_components", num_comp);
   assert(num_comp >= topol_handler->GetNumComponents());
   assert(comp_eqps.Size() == topol_handler->GetNumComponents());

   std::string dset_name;
   for (int c = 0; c < topol_handler->GetNumComponents(); c++)
   {
      assert(comp_eqps[c]);
      dset_name = topol_handler->GetComponentName(c);

      comp_eqps[c]->LoadEQPForIntegrator(IntegratorType::DOMAIN, 0, grp_id, dset_name + "_integ0");
      if (full_dg)
         comp_eqps[c]->LoadEQPForIntegrator(IntegratorType::INTERIORFACE, 0, grp_id, dset_name + "_integ1");

      Mesh *comp = topol_handler->GetComponentMesh(c);
      for (int b = 0; b < comp->bdr_attributes.Size(); b++)
         comp_eqps[c]->LoadEQPForIntegrator(IntegratorType::BDRFACE, b, grp_id,
                                            dset_name + "_bdr" + std::to_string(b));
   }  // for (int c = 0; c < num_comp; c++)

   errf = H5Gclose(grp_id);
   assert(errf >= 0);

   itf_eqp->LoadEQPForIntegrator(0, file_id, "interface_integ0");

   errf = H5Fclose(file_id);
   assert(errf >= 0);
}

void NLElastSolver::AssembleROMNlinOper()
{
   assert(topol_mode == TopologyHandlerMode::COMPONENT);
   assert(comp_eqps.Size() == topol_handler->GetNumComponents());

   DenseMatrix *basis;
   HyperReductionIntegrator *nl_integ_tmp = NULL;
   for (int m = 0; m < numSub; m++)
   {
      int c_type = topol_handler->GetMeshType(m);
      int idx = rom_handler->GetBlockIndex(m, 0);
      rom_handler->GetDomainBasis(idx, basis);

      subdomain_eqps[m] = new ROMNonlinearForm(basis->NumCols(), fes[m], false);

      nl_integ_tmp = new HyperelasticNLFIntegratorHR(model);
      nl_integ_tmp->SetIntRule(ir_nl);
      subdomain_eqps[m]->AddDomainIntegrator(nl_integ_tmp);
      subdomain_eqps[m]->SetDomainEQPElems(0,
         comp_eqps[c_type]->GetEQPForIntegrator(IntegratorType::DOMAIN, 0));

      if (full_dg)
      {
         nl_integ_tmp = new DGHyperelasticNLFIntegrator(model, alpha, kappa);
         nl_integ_tmp->SetIntRule(ir_face);
         subdomain_eqps[m]->AddInteriorFaceIntegrator(nl_integ_tmp);
         subdomain_eqps[m]->SetInteriorEQPElems(0,
            comp_eqps[c_type]->GetEQPForIntegrator(IntegratorType::INTERIORFACE, 0));
      }

      /* Dirichlet boundaries, same as SetupDomainBCOperators */
      Array<int> *bdr_c2g = topol_handler->GetBdrAttrComponentToGlobalMap(m);
      int bidx = 0;
      for (int b = 0; b < bdr_c2g->Size(); b++)
      {
         int global_idx = global_bdr_attributes.Find((*bdr_c2g)[b]);
         if (global_idx < 0) continue;
         if (bdr_type[global_idx] != BoundaryType::DIRICHLET) continue;
         if (!BCExistsOnBdr(global_idx)) continue;

         nl_integ_tmp = new DGHyperelasticNLFIntegrator(model, alpha, kappa, bdr_coeffs[global_idx]);
         nl_integ_tmp->SetIntRule(ir_face);
         subdomain_eqps[m]->AddBdrFaceIntegrator(nl_integ_tmp, *bdr_markers[global_idx]);
         subdomain_eqps[m]->SetBdrEQPElems(bidx,
            comp_eqps[c_type]->GetEQPForIntegrator(IntegratorType::BDRFACE, b));
         bidx++;
      }  // for (int b = 0; b < bdr_c2g->Size(); b++)

      subdomain_eqps[m]->SetBasis(*basis);
      subdomain_eqps[m]->SetPrecomputeMode(false);
   }  // for (int m = 0; m < numSub; m++)

   /* ROMInterfaceForm is already loaded */
}

void NLElastSolver::SolveROM()
{
   // Newton starts from the projection of U, a random initial guess is not admissible.
   if (!config.GetOption<bool>("rom_solver/use_restart", false))
      mfem_error("NLElastSolver::SolveROM - rom_solver/use_restart must be true!\n");

   // View vector for U.
   BlockVector *U_domain = new BlockVector(U->GetData(), domain_offsets);

   assert(subdomain_eqps.Size() == numSub);
   for (int m = 0; m < numSub; m++) assert(subdomain_eqps[m]);
   NLElastEQPROM *rom_oper = new NLElastEQPROM(rom_handler, subdomain_eqps, itf_eqp, direct_solve);

   const int nsteps = config.GetOption<int>("solver/load_steps", 1);
   const int print_level = config.GetOption<int>("rom_solver/print_level", 0);
   for (int step = 1; step <= nsteps; step++)
   {
      const double t = double(step) / nsteps;
      SetLoadFactor(t);
      AssembleRHS();
      if (nsteps > 1 && print_level >= 0)
         printf("ROM load step %d/%d (t = %.3f)\n", step, nsteps, t);
      ProjectRHSOnReducedBasis();

      rom_handler->NonlinearSolve(*rom_oper, U_domain);
   }

   delete rom_oper;
   delete U_domain;
}
