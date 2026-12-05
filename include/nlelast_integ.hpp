// Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#ifndef SCALEUPROM_NLELAST_INTEG_HPP
#define SCALEUPROM_NLELAST_INTEG_HPP

#include "mfem.hpp"
#include "hyperreduction_integ.hpp"
#include "interfaceinteg.hpp"

namespace mfem
{

   /// Abstract class for hyperelastic models that work with DG methods
   class DGHyperelasticModel
   {
   protected:
      ElementTransformation *Ttr; /**< Reference-element to target-element
                                       transformation. */

   public:
      DGHyperelasticModel() : Ttr(NULL) {}
      virtual ~DGHyperelasticModel() {}

      void SetTransformation(ElementTransformation &Ttr_) { Ttr = &Ttr_; }
      virtual double EvalW(const DenseMatrix &Jpt) const = 0;
      virtual void EvalP(const DenseMatrix &Jpt, DenseMatrix &P) const = 0;
      virtual void SetMatParam(ElementTransformation &Trans, const IntegrationPoint &ip)const = 0;
      virtual void SetMatParam(FaceElementTransformations &Trans, const IntegrationPoint &ip)const = 0;
      virtual void GetMatParam(Vector &params) const = 0;

      // The penalty weight depends on the deformation gradient Jpt for nonlinear materials.
      virtual double EvalDGWeight(const double w, ElementTransformation &Ttr, const IntegrationPoint &ip, const DenseMatrix &Jpt) const = 0;

      virtual void EvalDmat(const int dim, const int dof, const DenseMatrix &DS, const DenseMatrix &J, DenseMatrix &Dmat)const = 0;

      // vol is lambda or K, shear is mu.
      virtual void SetMaterial(const double vol, const double shear) = 0;
   };

   class LinElastMaterialModel : public DGHyperelasticModel
   {
   protected:
      ConstantCoefficient *c_mu, *c_lambda;
      mutable double mu, lambda;

   public:
      LinElastMaterialModel(double mu_, double lambda_)
          : mu(mu_), lambda(lambda_) { c_mu = new ConstantCoefficient(mu), c_lambda = new ConstantCoefficient(lambda); }

      virtual void SetMatParam(ElementTransformation &Trans, const IntegrationPoint &ip) const;
      virtual void SetMatParam(FaceElementTransformations &Trans, const IntegrationPoint &ip) const;
      virtual void GetMatParam(Vector &params) const;
      virtual double EvalW(const DenseMatrix &J) const;

      virtual double EvalDGWeight(const double w, ElementTransformation &Ttr, const IntegrationPoint &ip, const DenseMatrix &Jpt) const;
      virtual void EvalP(const DenseMatrix &J, DenseMatrix &P) const;

      virtual void EvalDmat(const int dim, const int dof, const DenseMatrix &DS, const DenseMatrix &J, DenseMatrix &Dmat) const;

      virtual void SetMaterial(const double vol, const double shear)
      { lambda = vol; c_lambda->constant = vol; mu = shear; c_mu->constant = shear; }
   };

   class NeoHookeanHypModel : public DGHyperelasticModel
   {
   protected:
      mutable double mu, K, g;
      ConstantCoefficient *c_mu, *c_K, *c_g;
      ElementTransformation *Ttr;
      mutable DenseMatrix Z;    // dim x dim
      mutable DenseMatrix G, C; // dof x dim

   public:
      NeoHookeanHypModel(double mu_, double K_, double g_ = 1.0)
          : mu(mu_), K(K_), g(g_) { c_mu = new ConstantCoefficient(mu), c_K = new ConstantCoefficient(K), c_g = new ConstantCoefficient(g); }

      virtual void SetMatParam(ElementTransformation &Trans, const IntegrationPoint &ip) const;
      virtual void SetMatParam(FaceElementTransformations &Trans, const IntegrationPoint &ip) const;
      virtual void GetMatParam(Vector &params) const;
      virtual double EvalW(const DenseMatrix &J) const;

      virtual double EvalDGWeight(const double w, ElementTransformation &Ttr, const IntegrationPoint &ip, const DenseMatrix &Jpt) const;
      virtual void EvalP(const DenseMatrix &J, DenseMatrix &P) const;

      virtual void EvalDmat(const int dim, const int dof, const DenseMatrix &DS, const DenseMatrix &J, DenseMatrix &Dmat) const;

      virtual void SetMaterial(const double vol, const double shear)
      { K = vol; c_K->constant = vol; mu = shear; c_mu->constant = shear; }
   };

   // DG face integrator for nonlinear elastic DG.
   // With uD, the Dirichlet data is penalized here with the same weight as u.
   class DGHyperelasticNLFIntegrator : virtual public HyperReductionIntegrator
   {

   public:
      DGHyperelasticNLFIntegrator(DGHyperelasticModel *m, double alpha_, double kappa_, VectorCoefficient *uD_ = NULL)
          : HyperReductionIntegrator(), model(m), alpha(alpha_), kappa(kappa_), uD(uD_) {}

      virtual void AssembleFaceVector(const FiniteElement &el1,
                                      const FiniteElement &el2,
                                      FaceElementTransformations &Trans,
                                      const Vector &elfun, Vector &elvect);

      virtual void AssembleFaceGrad(const FiniteElement &el1,
                                    const FiniteElement &el2,
                                    FaceElementTransformations &Tr,
                                    const Vector &elfun, DenseMatrix &elmat);

      virtual void AssembleQuadratureVector(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &T,
                                            const IntegrationPoint &ip,
                                            const double &iw,
                                            const Vector &eltest,
                                            Vector &elquad) override;

      virtual void AssembleQuadratureGrad(const FiniteElement &el1,
                                          const FiniteElement &el2,
                                          FaceElementTransformations &T,
                                          const IntegrationPoint &ip,
                                          const double &iw,
                                          const Vector &eltest,
                                          DenseMatrix &quadmat) override;

   protected:
      DGHyperelasticModel *model;
      double alpha, kappa;
      VectorCoefficient *uD;
      Vector u_dir;

      DenseMatrix PMatI1, DSh1, DS1, Jpt1, invJ1, P1, Dmat1;
      DenseMatrix PMatI2, DSh2, DS2, Jpt2, invJ2, P2, Dmat2;
      Vector shape1, tau1, wnor1;
      Vector shape2, tau2, wnor2;

      Vector nor;                      // nor = |weight(J_face)| n
      // 'jmat' corresponds to the term: kappa <h^{-1} {lambda + 2 mu} [u], [v]>
      DenseMatrix jmat;

      void SetSizes(const int dim, const int ndofs1, const int ndofs2, const Vector &elfun);

      // Contribution of a single quadrature point
      void AssemblePointVector(const FiniteElement &el1, const FiniteElement &el2,
                               FaceElementTransformations &Trans, const IntegrationPoint &ip,
                               const double w, const int ndofs2, const Vector &elfun, Vector &elvect);
      void AssemblePointGrad(const FiniteElement &el1, const FiniteElement &el2,
                             FaceElementTransformations &Tr, const IntegrationPoint &ip,
                             const double w, const int ndofs2, DenseMatrix &elmat);

   public:
      static void AssembleBlock(
          const int dim, const int row_ndofs, const int col_ndofs,
          const int row_offset, const int col_offset, const Vector &row_shape,
          const Vector &col_shape, const double jmatcoef,
          const Vector &wnor, const DenseMatrix &Dmat, DenseMatrix &elmat, DenseMatrix &jmat);

      static void AssembleJmat(
          const int dim, const int row_ndofs, const int col_ndofs,
          const int row_offset, const int col_offset, const Vector &row_shape,
          const Vector &col_shape, const double jmatcoef, DenseMatrix &jmat);

      // elmat := -elmat + jmat
      static void AddJmat(const DenseMatrix &jmat, DenseMatrix &elmat);
   };

   // Domain integrator for nonlinear elastic DG.
   class HyperelasticNLFIntegratorHR : virtual public HyperReductionIntegrator
   {

   private:
      DGHyperelasticModel *model;
      //   Jrt: the Jacobian of the target-to-reference-element transformation.
      //   Jpr: the Jacobian of the reference-to-physical-element transformation.
      //   Jpt: the Jacobian of the target-to-physical-element transformation.
      //     P: represents dW_d(Jtp) (dim x dim).
      //   DSh: gradients of reference shape functions (dof x dim).
      //    DS: gradients of the shape functions in the target (stress-free)
      //        configuration (dof x dim).
      // PMatI: coordinates of the deformed configuration (dof x dim).
      // PMatO: reshaped view into the local element contribution to the operator
      //        output - the result of AssembleElementVector() (dof x dim).
      DenseMatrix DSh, DS, Jrt, Jpr, Jpt, P, PMatI, PMatO, Dmat;

   public:
      HyperelasticNLFIntegratorHR(DGHyperelasticModel *m) : HyperReductionIntegrator(), model(m)
      {
      }

      virtual void AssembleElementVector(const FiniteElement &el,
                                         ElementTransformation &trans,
                                         const Vector &elfun,
                                         Vector &elvect);

      virtual void AssembleElementGrad(const FiniteElement &el,
                                       ElementTransformation &trans,
                                       const Vector &elfun,
                                       DenseMatrix &elmat);

      virtual void AssembleH(const int dim, const int dof, const double w,
                             const DenseMatrix &J, DenseMatrix &elmat);

      virtual void AssembleQuadratureVector(const FiniteElement &el,
                                            ElementTransformation &T,
                                            const IntegrationPoint &ip,
                                            const double &iw,
                                            const Vector &eltest,
                                            Vector &elquad) override;

      virtual void AssembleQuadratureGrad(const FiniteElement &el,
                                          ElementTransformation &T,
                                          const IntegrationPoint &ip,
                                          const double &iw,
                                          const Vector &eltest,
                                          DenseMatrix &quadmat) override;
   };

   // Interface integrator for nonlinear elastic DG, same as the interior faces of DGHyperelasticNLFIntegrator.
   class InterfaceDGHyperelasticNLFIntegrator : public InterfaceNonlinearFormIntegrator
   {
   public:
      InterfaceDGHyperelasticNLFIntegrator(DGHyperelasticModel *m, double alpha_, double kappa_)
          : model(m), alpha(alpha_), kappa(kappa_) {}

      virtual void AssembleInterfaceVector(const FiniteElement &el1,
                                          const FiniteElement &el2,
                                          FaceElementTransformations &Tr1,
                                          FaceElementTransformations &Tr2,
                                          const Vector &elfun1, const Vector &elfun2,
                                          Vector &elvect1, Vector &elvect2) override;

      virtual void AssembleInterfaceGrad(const FiniteElement &el1,
                                         const FiniteElement &el2,
                                         FaceElementTransformations &Tr1,
                                         FaceElementTransformations &Tr2,
                                         const Vector &elfun1, const Vector &elfun2,
                                         Array2D<DenseMatrix*> &elmats) override;

      virtual void AssembleQuadratureVector(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &Tr1,
                                            FaceElementTransformations &Tr2,
                                            const IntegrationPoint &ip,
                                            const double &iw,
                                            const Vector &eltest1, const Vector &eltest2,
                                            Vector &elquad1, Vector &elquad2) override;

      virtual void AssembleQuadratureGrad(const FiniteElement &el1,
                                          const FiniteElement &el2,
                                          FaceElementTransformations &Tr1,
                                          FaceElementTransformations &Tr2,
                                          const IntegrationPoint &ip,
                                          const double &iw,
                                          const Vector &eltest1, const Vector &eltest2,
                                          Array2D<DenseMatrix*> &quadmats) override;

   protected:
      DGHyperelasticModel *model;
      double alpha, kappa;

      Vector nor;
      DenseMatrix jmat;

      Vector shape1, tau1, wnor1;
      Vector shape2, tau2, wnor2;
      DenseMatrix PMatI1, DSh1, DS1, Jpt1, invJ1, P1, Dmat1;
      DenseMatrix PMatI2, DSh2, DS2, Jpt2, invJ2, P2, Dmat2;

      // both sides together, since jmat couples them.
      Vector elfun_all, elvect_all;
      DenseMatrix elmat_all;

      void SetSizes(const int dim, const int ndofs1, const int ndofs2,
                    const Vector &elfun1, const Vector &elfun2);

      // Contribution of a single quadrature point
      void AssemblePointVector(const FiniteElement &el1, const FiniteElement &el2,
                               FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
                               const IntegrationPoint &ip, const double w);
      void AssemblePointGrad(const FiniteElement &el1, const FiniteElement &el2,
                             FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
                             const IntegrationPoint &ip, const double w);

      void SplitVector(const int dim, const int ndofs1, const int ndofs2, Vector &elvect1, Vector &elvect2);
      void SplitMatrix(const int dim, const int ndofs1, const int ndofs2, Array2D<DenseMatrix*> &elmats);
   };

} // namespace mfem

#endif
