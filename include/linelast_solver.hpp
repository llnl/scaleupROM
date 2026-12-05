// Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#ifndef SCALEUPROM_LINELAST_SOLVER_HPP
#define SCALEUPROM_LINELAST_SOLVER_HPP

#include "multiblock_solver.hpp"
#include "interfaceinteg.hpp"
#include "mfem.hpp"

// By convention we only use mfem namespace as default, not CAROM.
using namespace mfem;

class LinElastSolver : public MultiBlockSolver
{

   friend class ParameterizedProblem;

protected:
   // interface integrator
   InterfaceForm *a_itf = NULL;
   // int skip_zeros = 1;

   // System matrix for Bilinear case.
   Array2D<SparseMatrix *> mats;
   // For nonlinear problem
   // BlockOperator *globalMat;
   BlockMatrix *globalMat = NULL;
   SparseMatrix *globalMat_mono = NULL;

   // variables needed for direct solve
   HYPRE_BigInt sys_glob_size;
   HYPRE_BigInt sys_row_starts[2];
   HypreParMatrix *globalMat_hypre = NULL;
   MUMPSSolver *mumps = NULL;

   // operators
   Array<LinearForm *> bs;
   Array<BilinearForm *> as;

   // Lame constants for each subdomain, global boundary attribute ordering
   Array<Coefficient *> lambda_c;
   Array<Coefficient *> mu_c;
   Array<VectorCoefficient *> bdr_coeffs;
   Array<VectorCoefficient *> rhs_coeffs;

   // DG parameters specific to linear elasticity equation.
   double alpha = -1.0;
   double kappa = -1.0;

   // Initial Lame parameters if not set by parameterized problem
   double lambda = 1.0;
   double mu = 1.0;

   // Initial positions
   VectorCoefficient *init_x = NULL;

   // Stress fields for visualization: von Mises, then the components sigma_ij (i <= j).
   bool save_stress = false;
   int num_von_mises = 0;
   std::vector<std::string> stress_names;
   Array<FiniteElementSpace *> stress_fes;      // scalar space for each subdomain
   FiniteElementSpace *global_stress_fes = NULL;
   Array<GridFunction *> stress_visual, stress_error_visual;   // Size(numSub * stress_names.size())
   Array<GridFunction *> global_stress_visual, global_stress_error_visual;

   // Nodal reaction forces r = A u, only available with the assembled FOM.
   bool save_reaction = false;
   BlockVector *reaction = NULL;
   Array<GridFunction *> reaction_visual, global_reaction_visual;

   void ProjectStress(const Array<GridFunction *> &disp, Array<GridFunction *> &stress);
   void RegisterVisualField(const std::string &name, Array<GridFunction *> &gfs, const int k,
                            const int stride, Array<GridFunction *> &global_gfs);

public:
   LinElastSolver(TopologyHandler *input_topol_handler=NULL);

   virtual ~LinElastSolver();

   static const std::vector<std::string> GetVariableNames()
   {
      std::vector<std::string> varnames(1);
      varnames[0] = "solution";
      return varnames;
   }

   virtual void InitVariables();

   virtual void BuildOperators();
   virtual void BuildRHSOperators();
   virtual void BuildDomainOperators();

   virtual void Assemble();
   virtual void AssembleRHS();
   virtual void AssembleOperator();
   // For bilinear case.
   // system-specific.
   virtual void AssembleInterfaceMatrices();

   bool Solve(SampleGenerator *sample_generator = NULL) override;

   virtual void SetupBCVariables() override;
   virtual void SetupIC(std::function<void(const Vector &, double, Vector &)> F);
   virtual void AddBCFunction(std::function<void(const Vector &, double, Vector &)> F, const int battr = -1);
   virtual void AddBCFunction(const Vector &F, const int battr = -1);
   virtual void AddRHSFunction(std::function<void(const Vector &, double, Vector &)> F);
   virtual bool BCExistsOnBdr(const int &global_battr_idx);
   virtual void SetupBCOperators();
   virtual void SetupRHSBCOperators();
   virtual void SetupDomainBCOperators();

   // Component-wise assembly
   void BuildCompROMLinElems() override;
   void BuildBdrROMLinElems() override;
   void BuildItfaceROMLinElems() override;

   virtual void ProjectOperatorOnReducedBasis();

   void SanityCheckOnCoeffs();

   virtual bool SetParameterizedProblem(ParameterizedProblem *problem);

   void InitVisualization(const std::string& output_path = "") override;
   void SaveVisualization() override;

   // Also prints the relative error of the (plane strain) von Mises stress.
   void CompareSolution(BlockVector &test_U, Vector &error) override;
};

#endif
