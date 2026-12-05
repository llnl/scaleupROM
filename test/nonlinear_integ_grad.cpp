// Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#include<gtest/gtest.h>
#include "nonlinear_integ.hpp"
#include "hyperreduction_integ.hpp"
#include "interfaceinteg.hpp"
#include "nlelast_integ.hpp"
#include "input_parser.hpp"
#include "etc.hpp"

using namespace std;
using namespace mfem;

enum TestIntegratorType {
   DOMAIN, INTERIOR, BDR
};

void CheckGradient(NonlinearFormIntegrator *integ, const TestIntegratorType type, bool use_dg=false,
                   bool near_identity=false, double tol=1.0e-6)
{
   // 1. Parse command-line options.
   std::string mesh_file = config.GetRequiredOption<std::string>("mesh/filename");
   int order = config.GetOption<int>("discretization/order", 1);
   int num_refinement = config.GetOption<int>("mesh/uniform_refinement", 0);

   Mesh *mesh = new Mesh(mesh_file.c_str(), 1, 1);
   int dim = mesh->Dimension();

   for (int l = 0; l < num_refinement; l++)
   {
      mesh->UniformRefinement();
   }

   FiniteElementCollection *dg_coll(new DG_FECollection(order, dim));
   FiniteElementCollection *h1_coll(new H1_FECollection(order, dim));

   FiniteElementSpace *fes;
   if (use_dg)
   {
      fes = new FiniteElementSpace(mesh, dg_coll, dim);
   }
   else
   {
      fes = new FiniteElementSpace(mesh, h1_coll, dim);
   }

   Array<int> ess_attr(mesh->bdr_attributes.Max()), ess_tdof(0);
   ess_attr = 0;
   ess_attr[3] = 1;

   // if (!use_dg)
   //    fes->GetEssentialTrueDofs(ess_attr, ess_tdof);

   // 12. Create the grid functions u and p. Compute the L2 error norms.
   GridFunction u(fes), us(fes);
   if (near_identity)
   {
      VectorFunctionCoefficient identity(dim, [](const Vector &x, Vector &y) { y = x; });
      u.ProjectCoefficient(identity);
      for (int k = 0; k < u.Size(); k++)
      {
         u[k] += 1.0e-4 * (UniformRandom() - 0.5);
         us[k] = UniformRandom();
      }
   }
   else
   {
      for (int k = 0; k < u.Size(); k++)
      {
         u[k] = UniformRandom();
         us[k] = UniformRandom();
      }
   }

   NonlinearForm *nform(new NonlinearForm(fes));
   ConstantCoefficient one(1.0);

   IntegrationRule gll_ir_nl = IntRules.Get(fes->GetFE(0)->GetGeomType(),
                                             (int)(ceil(1.5 * (2 * fes->GetMaxElementOrder() - 1))));
   integ->SetIntRule(&gll_ir_nl);
   switch (type)
   {
      case TestIntegratorType::DOMAIN:
         nform->AddDomainIntegrator(integ);
         break;
      case TestIntegratorType::INTERIOR:
         nform->AddInteriorFaceIntegrator(integ);
         break;
      case TestIntegratorType::BDR:
         nform->AddBdrFaceIntegrator(integ, ess_attr);
         break;
      default:
         mfem_error("Unknown integrator type!");
         break;
   }
   
   // if (!use_dg)
   //    nform->SetEssentialTrueDofs(ess_tdof);

   Vector Nu(u.Size());
   nform->Mult(u, Nu);
   double J0 = us * (Nu);
   printf("J0: %.5E\n", J0);

   // Operator &jac(nform->GetGradient(u));
   SparseMatrix *jac = dynamic_cast<SparseMatrix *>(&(nform->GetGradient(u)));
   Vector grad(u.Size());
   jac->MultTranspose(us, grad);
   double gg = grad * grad;
   printf("gg: %.5E\n", gg);

   // EXPECT_TRUE(gg > 1.0e-12);

   // printf("N[u]\n");
   // for (int k = 0 ; k < Nu.Size(); k++)
   //    printf("%.1E\t", Nu(k));
   // printf("\n");

   // printf("jac_mat\n");
   // DenseMatrix jac_mat;
   // jac->ToDenseMatrix(jac_mat);
   // for (int i = 0; i < jac_mat.NumRows(); i++)
   // {
   //    for (int j = 0; j < jac_mat.NumCols(); j++)
   //    {
   //       printf("%.1E\t", jac_mat(i, j));
   //    }
   //    printf("\n");
   // }

   GridFunction u0(fes);
   u0 = u;

   double error1 = 1.0e10;
   printf("%10s\t%10s\t%10s\t%10s\t%10s\n", "amp", "J0", "J1", "dJdx", "error");
   for (int k = 0; k < 40; k++)
   {
      double amp = pow(10.0, -0.25 * k);
      double dx = amp;
      if (gg > 1.0e-14) dx /= sqrt(gg);

      u.Set(1.0, u0);
      u.Add(dx, grad);

      nform->Mult(u, Nu);
      double J1 = us * (Nu);
      double dJdx = (J1 - J0) / dx;
      double error = abs((dJdx - gg));
      if (gg > 1.0e-14) error /= abs(gg);

      printf("%.5E\t%.5E\t%.5E\t%.5E\t%.5E\n", amp, J0, J1, dJdx, error);

      if (k > 4)
      {
         if (error > error1)
            break;
         else
            error1 = error;
      }
   }
   EXPECT_TRUE(error1 < tol);

   // 17. Free the used memory.
   delete nform;
   delete fes;
   delete dg_coll;
   delete h1_coll;
   delete mesh;

   return;
}

/**
 * Simple smoke test to make sure Google Test is properly linked
 */
TEST(GoogleTestFramework, GoogleTestFrameworkFound) {
   SUCCEED();
}

TEST(IncompressibleInviscidFlux, Test_grad)
{
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;
   // config.dict_["mesh"]["uniform_refinement"] = 2;

   bool use_dg = config.GetOption<bool>("discretization/full-discrete-galerkin", false);

   ConstantCoefficient pi(3.141592);
   auto *nlc_nlfi = new IncompressibleInviscidFluxNLFIntegrator(pi);
   // auto *nlc_nlfi = new VectorConvectionNLFIntegrator(pi);
    
   CheckGradient(nlc_nlfi, TestIntegratorType::DOMAIN, use_dg);

   return;
}

TEST(DGLaxFriedrichsFlux, Test_grad_interior)
{
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;

   ConstantCoefficient pi(3.141592);
   auto *nlc_nlfi = new DGLaxFriedrichsFluxIntegrator(pi);
    
   CheckGradient(nlc_nlfi, TestIntegratorType::INTERIOR, true);

   return;
}

TEST(DGLaxFriedrichsFlux, Test_grad_bdr)
{
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;

   ConstantCoefficient pi(3.141592);
   auto *nlc_nlfi = new DGLaxFriedrichsFluxIntegrator(pi);
    
   CheckGradient(nlc_nlfi, TestIntegratorType::BDR, true);

   return;
}

TEST(DGTemamFlux, Test_grad_interior)
{
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;

   ConstantCoefficient pi(3.141592);
   auto *nlc_nlfi = new DGTemamFluxIntegrator(pi);
    
   CheckGradient(nlc_nlfi, TestIntegratorType::INTERIOR, true);

   return;
}

TEST(DGTemamFlux, Test_grad_bdr)
{
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;

   ConstantCoefficient pi(3.141592);
   auto *nlc_nlfi = new DGTemamFluxIntegrator(pi);
    
   CheckGradient(nlc_nlfi, TestIntegratorType::BDR, true);

   return;
}

TEST(VectorConvectionTrilinearFormIntegrator, Test_grad)
{
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;

   ConstantCoefficient pi(3.141592);
   auto *nlc_nlfi = new VectorConvectionTrilinearFormIntegrator(pi);
    
   CheckGradient(nlc_nlfi, TestIntegratorType::DOMAIN, false);

   return;
}

TEST(TemamTrilinearFormIntegrator, Test_grad)
{
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;

   ConstantCoefficient pi(3.141592);
   auto *nlc_nlfi = new TemamTrilinearFormIntegrator(pi);
    
   CheckGradient(nlc_nlfi, TestIntegratorType::DOMAIN, false);

   return;
}

TEST(HyperelasticNLFIntegratorHR, Test_grad)
{
   SetUniformRandomSeed(42);
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;
   config.dict_["mesh"]["filename"] = "meshes/test.1x1.mesh";

   double mu = 2.33;
   double K = 3.14;
   NeoHookeanHypModel model(mu, K);

   auto *nlc_nlfi = new HyperelasticNLFIntegratorHR(&model);

   CheckGradient(nlc_nlfi, TestIntegratorType::DOMAIN, false, true);

   return;
}

/*
   kappa = 0 checks the stress term exactly.
   The penalty weight is frozen in the gradient,
   so kappa != 0 is only checked with a loose tolerance.
*/
TEST(DGHyperelasticNLFIntegrator, Test_grad_bdr)
{
   SetUniformRandomSeed(42);
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;
   config.dict_["mesh"]["filename"] = "meshes/test.1x1.mesh";

   double mu = 2.33;
   double K = 3.14;
   NeoHookeanHypModel model(mu, K);
   VectorFunctionCoefficient uD(2, [](const Vector &x, Vector &y) { y = x; });

   auto *nlc_nlfi = new DGHyperelasticNLFIntegrator(&model, 0.0, 0.0, &uD);

   CheckGradient(nlc_nlfi, TestIntegratorType::BDR, true, true);

   return;
}

TEST(DGHyperelasticNLFIntegrator, Test_grad_int)
{
   SetUniformRandomSeed(42);
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;
   config.dict_["mesh"]["filename"] = "meshes/test.2x1.mesh";

   double mu = 2.33;
   double K = 3.14;
   NeoHookeanHypModel model(mu, K);

   auto *nlc_nlfi = new DGHyperelasticNLFIntegrator(&model, 0.0, 0.0);

   CheckGradient(nlc_nlfi, TestIntegratorType::INTERIOR, true, true);

   return;
}

TEST(DGHyperelasticNLFIntegrator, Test_grad_bdr_penalty)
{
   SetUniformRandomSeed(42);
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;
   config.dict_["mesh"]["filename"] = "meshes/test.1x1.mesh";

   double mu = 2.33;
   double K = 3.14;
   NeoHookeanHypModel model(mu, K);
   VectorFunctionCoefficient uD(2, [](const Vector &x, Vector &y) { y = x; });

   auto *nlc_nlfi = new DGHyperelasticNLFIntegrator(&model, 0.0, -1.0, &uD);

   CheckGradient(nlc_nlfi, TestIntegratorType::BDR, true, true, 0.1);

   return;
}

TEST(DGHyperelasticNLFIntegrator, Test_grad_int_penalty)
{
   SetUniformRandomSeed(42);
   config = InputParser("inputs/dd_mms.yml");
   config.dict_["discretization"]["order"] = 1;
   config.dict_["mesh"]["filename"] = "meshes/test.2x1.mesh";

   double mu = 2.33;
   double K = 3.14;
   NeoHookeanHypModel model(mu, K);

   auto *nlc_nlfi = new DGHyperelasticNLFIntegrator(&model, 0.0, -1.0);

   CheckGradient(nlc_nlfi, TestIntegratorType::INTERIOR, true, true, 0.1);

   return;
}

int main(int argc, char* argv[])
{
   MPI_Init(&argc, &argv);
   ::testing::InitGoogleTest(&argc, argv);
   int result = RUN_ALL_TESTS();
   MPI_Finalize();
   return result;
}