// Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#ifndef SCALEUPROM_NLELAST_SOLVER_HPP
#define SCALEUPROM_NLELAST_SOLVER_HPP

#include "multiblock_solver.hpp"
#include "interfaceinteg.hpp"
#include "mfem.hpp"
#include "nlelast_integ.hpp"
#include "rom_nonlinearform.hpp"
#include "rom_interfaceform.hpp"

// By convention we only use mfem namespace as default, not CAROM.
using namespace mfem;

// A proxy Operator used for FOM Newton Solver.
// Similar to SteadyNSOperator.
class NLElastOperator : public Operator
{
protected:
   bool direct_solve;

   mutable Vector x_u;

   Array<int> u_offsets;
   InterfaceForm *nl_itf = NULL;
   Array<NonlinearForm *> hs;
   BlockOperator *Hop = NULL;

   // Jacobian matrix objects
   mutable Array2D<SparseMatrix *> hs_mats;
   mutable BlockMatrix *hs_jac = NULL;
   mutable SparseMatrix *mono_jac = NULL;
   mutable HypreParMatrix *jac_hypre = NULL;

   HYPRE_BigInt sys_glob_size;
   mutable HYPRE_BigInt sys_row_starts[2];
public:
   NLElastOperator(const int height_, const int width_, Array<NonlinearForm *> &hs_, InterfaceForm *nl_itf_,
                   Array<int> &u_offsets_, const bool direct_solve_=true);

   virtual ~NLElastOperator();

   virtual void Mult(const Vector &x, Vector &y) const;
   virtual Operator &GetGradient(const Vector &x) const;
};

// EQP ROM operator. Similar to SteadyNSEQPROM, but without a linear operator.
class NLElastEQPROM : public Operator
{
protected:
   bool direct_solve;

   Array<ROMNonlinearForm *> hs; // not owned by NLElastEQPROM.
   ROMInterfaceForm *itf = NULL; // not owned by NLElastEQPROM.

   int numSub;
   Array<int> block_offsets;
   Array<Array<int> *> block_idxs;

   mutable Vector x_comp, y_comp;
   mutable SparseMatrix *jac_mono = NULL;
   mutable HypreParMatrix *jac_hypre = NULL;

   HYPRE_BigInt sys_glob_size;
   mutable HYPRE_BigInt sys_row_starts[2];

public:
   NLElastEQPROM(ROMHandlerBase *rom_handler, Array<ROMNonlinearForm *> &hs_,
                 ROMInterfaceForm *itf_, const bool direct_solve_=true);

   virtual ~NLElastEQPROM();

   virtual void Mult(const Vector &x, Vector &y) const;
   virtual Operator &GetGradient(const Vector &x) const;
};

class NLElastSolver : public MultiBlockSolver
{

   friend class ParameterizedProblem;
   friend class NLElastOperator;

protected:
   // interface integrator
   InterfaceForm *a_itf = NULL;

   // operators
   Array<LinearForm *> bs;
   Array<NonlinearForm *> as;

   Array<VectorFunctionCoefficient *> bdr_coeffs;
   Array<VectorFunctionCoefficient *> rhs_coeffs;

   // DG parameters, only IIPG (alpha = 0) is supported.
   double alpha = 0.0;
   double kappa = -1.0;

   DGHyperelasticModel *model = NULL;
   bool own_model = false;

   // Initial positions, the solution is the deformed position x + u.
   VectorFunctionCoefficient *init_x = NULL;

   // EQP
   const IntegrationRule *ir_nl = NULL;
   const IntegrationRule *ir_face = NULL;
   Array<ROMNonlinearForm *> comp_eqps, subdomain_eqps;
   ROMInterfaceForm *itf_eqp = NULL;

public:
   NLElastSolver(DGHyperelasticModel *_model = NULL);

   virtual ~NLElastSolver();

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
   virtual void AssembleInterfaceMatrices();

   bool Solve(SampleGenerator *sample_generator = NULL) override;

   // Load factor t in (0, 1], the BC and RHS functions are scaled with t.
   virtual void SetLoadFactor(const double t);

   virtual void SetupBCVariables() override;
   virtual void SetupIC(std::function<void(const Vector &, double, Vector &)> F);
   virtual void AddBCFunction(std::function<void(const Vector &, double, Vector &)> F, const int battr = -1);
   virtual void AddRHSFunction(std::function<void(const Vector &, double, Vector &)> F);
   virtual bool BCExistsOnBdr(const int &global_battr_idx);
   virtual void SetupBCOperators();
   virtual void SetupRHSBCOperators();
   virtual void SetupDomainBCOperators();

   // Component-wise assembly, the linear ROM elements are zero.
   virtual void BuildCompROMLinElems() override;
   virtual void BuildBdrROMLinElems() override;
   virtual void BuildItfaceROMLinElems() override;
   void AssembleROMMat() override;

   virtual void ProjectOperatorOnReducedBasis();

   virtual bool SetParameterizedProblem(ParameterizedProblem *problem) override;

   // EQP
   virtual void InitROMHandler() override;
   virtual void AllocateROMNlinElems() override;
   virtual void TrainROMEQPElems(SampleGenerator *sample_generator) override;
   virtual void SaveROMNlinElems(const std::string &input_prefix) override;
   virtual void LoadROMNlinElems(const std::string &input_prefix) override;
   virtual void AssembleROMNlinOper() override;
   virtual void SolveROM() override;
};

#endif
