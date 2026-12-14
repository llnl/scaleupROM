// Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#include "nlelast_integ.hpp"

using namespace std;
namespace mfem
{
double LinElastMaterialModel::EvalW(const DenseMatrix &J) const
{
   mfem_error("LinElastMaterialModel::EvalW is not implemented yet!\n");
   return 0.0;
}

double LinElastMaterialModel::EvalDGWeight(const double w, ElementTransformation &Ttr, const IntegrationPoint &ip, const DenseMatrix &Jpt) const
{
   const double wL = w * c_lambda->Eval(Ttr, ip);
   const double wM = w * c_mu->Eval(Ttr, ip);
   return wL + 2.0*wM;
}

void LinElastMaterialModel::SetMatParam(ElementTransformation &Trans, const IntegrationPoint &ip) const
{
   mu = c_mu->Eval(Trans, ip);
   lambda = c_lambda->Eval(Trans, ip);
}

void LinElastMaterialModel::SetMatParam(FaceElementTransformations &Trans, const IntegrationPoint &ip) const
{
   mu = c_mu->Eval(Trans, ip);
   lambda = c_lambda->Eval(Trans, ip);
}

void LinElastMaterialModel::GetMatParam(Vector &params) const
{
   params.SetSize(2);
   params[0] = lambda;
   params[1] = mu;
}

void LinElastMaterialModel::EvalP(const DenseMatrix &J, DenseMatrix &P) const
{
   // stress = 2*M*e(u) + L*tr(e(u))*I, where
   //   e(u) = (1/2)*(grad(u) + grad(u)^T)
   const int dim = J.Size();
   double L = lambda;
   const double mu2 = 2.0*mu;
   if (dim == 2)
   {
      L *= (J(0,0) + J(1,1));
      P(0,0) = mu2*J(0,0) + L;
      P(1,1)  = mu2*J(1,1) + L;
      P(1,0)  = mu*(J(0,1) + J(1,0));
      P(0,1)  = mu*(J(0,1) + J(1,0));
   }
   else if (dim == 3)
   {
      L *= (J(0,0) + J(1,1) + J(2,2));
      P(0,0) = mu2*J(0,0) + L;
      P(1,1) = mu2*J(1,1) + L;
      P(2,2) = mu2*J(2,2) + L;
      P(0,1) = mu*(J(0,1) + J(1,0));
      P(1,0) = mu*(J(0,1) + J(1,0));
      P(0,2) = mu*(J(0,2) + J(2,0));
      P(2,0) = mu*(J(0,2) + J(2,0));
      P(1,2) = mu*(J(1,2) + J(2,1));
      P(2,1) = mu*(J(1,2) + J(2,1));
   }
}

void LinElastMaterialModel::EvalDmat(const int dim, const int dof, const DenseMatrix &DS, const DenseMatrix &J, DenseMatrix &Dmat) const
{
   for (size_t i = 0; i < dim; i++)
   {
      for (size_t j = 0; j < dim; j++) // Looping over each entry in residual
      {
         const int S_ij = j * dim + i;

         for (size_t m = 0; m < dof; m++)
         for (size_t n = 0; n < dim; n++) // Looping over derivatives with respect to U
         {
            const int U_mn = n * dof + m;
            Dmat(S_ij, U_mn) = ((i == j) ? lambda * DS(m,n) : 0.0);
            Dmat(S_ij, U_mn) += ((n == i) ? mu * DS(m,j) : 0.0);
            Dmat(S_ij, U_mn) += ((n == j) ? mu * DS(m,i) : 0.0);
         }
      }
   }
}

double NeoHookeanHypModel::EvalW(const DenseMatrix &J) const
{
   int dim = J.Width();

   double dJ = J.Det();
   double sJ = dJ/g;
   double bI1 = pow(dJ, -2.0/dim)*(J*J); // \bar{I}_1

   return 0.5*(mu*(bI1 - dim) + K*(sJ - 1.0)*(sJ - 1.0));
}

double NeoHookeanHypModel::EvalDGWeight(const double w, ElementTransformation &Ttr, const IntegrationPoint &ip, const DenseMatrix &Jpt) const
{
   // Scale K and mu with the linearized stiffness at Jpt, both factors are 1 at Jpt = I.
   const int dim = Jpt.Width();
   const double dJ = Jpt.Det();
   const double vol_coef = std::max(1.0, dJ * (2.0*dJ - 1.0));
   const double dev_coef = std::max(1.0, pow(std::abs(dJ), -2.0/dim) * (Jpt*Jpt) / dim);

   const double wK = w * c_K->Eval(Ttr, ip);
   const double wM = w * c_mu->Eval(Ttr, ip);
   return wK*vol_coef + 2.0*wM*dev_coef;
}

void NeoHookeanHypModel::SetMatParam(ElementTransformation &Trans, const IntegrationPoint &ip) const
{
   mu = c_mu->Eval(Trans, ip);
   K = c_K->Eval(Trans, ip);
}

void NeoHookeanHypModel::SetMatParam(FaceElementTransformations &Trans, const IntegrationPoint &ip) const
{
   mu = c_mu->Eval(Trans, ip);
   K = c_K->Eval(Trans, ip);
}

void NeoHookeanHypModel::GetMatParam(Vector &params) const
{
   params.SetSize(2);
   params[0] = K;
   params[1] = mu;
}

void NeoHookeanHypModel::EvalP(const DenseMatrix &J, DenseMatrix &P) const
{
   int dim = J.Width();

   Z.SetSize(dim);
   CalcAdjugateTranspose(J, Z);

   double dJ = J.Det();
   double a  = mu*pow(dJ, -2.0/dim);
   double b  = K*(dJ/g - 1.0)/g - a*(J*J)/(dim*dJ);

   P = 0.0;
   P.Add(a, J);
   P.Add(b, Z);
}

void NeoHookeanHypModel::EvalDmat(const int dim, const int dof, const DenseMatrix &DS, const DenseMatrix &J, DenseMatrix &Dmat) const
{
   double dJ = J.Det();
   double sJ = dJ/g;
   double a  = mu*pow(dJ, -2.0/dim);
   double bc = a*(J*J)/dim;
   double b  = bc - K*sJ*(sJ - 1.0);
   double c  = 2.0*bc/dim + K*sJ*(2.0*sJ - 1.0);

   Z.SetSize(dim);
   G.SetSize(dof, dim);
   C.SetSize(dof, dim);

   CalcAdjugateTranspose(J, Z);
   Z *= (1.0/dJ); // Z = J^{-t}

   MultABt(DS, J, C); // C = DS J^t
   MultABt(DS, Z, G); // G = DS J^{-1}

   const double a2 = a * (-2.0/dim);

   for (size_t i = 0; i < dim; i++)
   for (size_t j = 0; j < dim; j++) // Looping over each entry in residual
   {
      const int S_ij = j * dim + i;

      for (size_t m = 0; m < dof; m++)
      for (size_t n = 0; n < dim; n++) // Looping over derivatives with respect to U
      {
         const int U_mn = n * dof + m;

         const double s1 = (i==n) ?  a * DS(m,j) : 0.0;
         const double s2 = a2 * (J(i,j)*G(m,n) + Z(i,j)*C(m,n))
               + b*Z(n,j)*G(m,i) + c*Z(i,j)*G(m,n);

         Dmat(S_ij, U_mn) = s1 + s2;
      }
   }
}

void DGHyperelasticNLFIntegrator::AssembleJmat(
   const int dim, const int row_ndofs, const int col_ndofs,
   const int row_offset, const int col_offset, const Vector &row_shape,
   const Vector &col_shape, const double jmatcoef, DenseMatrix &jmat)
{
   for (int d = 0; d < dim; ++d)
   {
      const int jo = col_offset + d*col_ndofs;
      const int io = row_offset + d*row_ndofs;
      for (int jdof = 0, j = jo; jdof < col_ndofs; ++jdof, ++j)
      {
         const double sj = jmatcoef * col_shape(jdof);
         for (int i = max(io,j), idof = i - io; idof < row_ndofs; ++idof, ++i)
         {
            jmat(i, j) += row_shape(idof) * sj;
         }
      }
   }
}

void DGHyperelasticNLFIntegrator::AssembleBlock(
   const int dim, const int row_ndofs, const int col_ndofs,
   const int row_offset, const int col_offset, const Vector &row_shape,
   const Vector &col_shape, const double jmatcoef,
   const Vector &wnor, const DenseMatrix &Dmat, DenseMatrix &elmat, DenseMatrix &jmat)
{
   for (int n = 0, jj = col_offset; n < dim; ++n)
   {
      for (int m = 0; m < col_ndofs; ++m, ++jj)
      {
         const int mn = n * col_ndofs + m;
         for (int j = 0, ii = row_offset; j < dim; ++j)
         {
            for (int i = 0; i < row_ndofs; ++i, ++ii)
            {
               double temp = 0.0;
               for (size_t k = 0; k < dim; k++)
               {
                  const int S_jk = k * dim + j;
                  temp += Dmat(S_jk, mn) * wnor(k);
               }
               elmat(ii, jj) += row_shape(i) * temp;
            }
         }
      }
   }

   if (jmatcoef == 0.0) { return; }

   AssembleJmat(dim, row_ndofs, col_ndofs, row_offset, col_offset, row_shape, col_shape, jmatcoef, jmat);
}

void DGHyperelasticNLFIntegrator::AddJmat(const DenseMatrix &jmat, DenseMatrix &elmat)
{
   elmat *= -1.0;
   for (int i = 0; i < elmat.Height(); ++i)
   {
      for (int j = 0; j < i; ++j)
      {
         double mij = jmat(i,j);
         elmat(i,j) += mij;
         elmat(j,i) += mij;
      }
      elmat(i,i) += jmat(i,i);
   }
}

void DGHyperelasticNLFIntegrator::SetSizes(const int dim, const int ndofs1, const int ndofs2, const Vector &elfun)
{
   nor.SetSize(dim);

   shape1.SetSize(ndofs1);
   PMatI1.UseExternalData(const_cast<double *>(elfun.GetData()), ndofs1, dim);
   DSh1.SetSize(ndofs1, dim);
   DS1.SetSize(ndofs1, dim);
   Jpt1.SetSize(dim);
   invJ1.SetSize(dim);
   P1.SetSize(dim);
   tau1.SetSize(dim);
   wnor1.SetSize(dim);
   Dmat1.SetSize(dim * dim, dim * ndofs1);

   if (ndofs2)
   {
      shape2.SetSize(ndofs2);
      PMatI2.UseExternalData(const_cast<double *>(elfun.GetData()) + ndofs1*dim, ndofs2, dim);
      DSh2.SetSize(ndofs2, dim);
      DS2.SetSize(ndofs2, dim);
      Jpt2.SetSize(dim);
      invJ2.SetSize(dim);
      P2.SetSize(dim);
      tau2.SetSize(dim);
      wnor2.SetSize(dim);
      Dmat2.SetSize(dim * dim, dim * ndofs2);
   }
}

// The stress is nonlinear in Jpt, so DS is the physical gradient (CalcInverse)
// and only the penalty uses w / Weight().
void DGHyperelasticNLFIntegrator::AssemblePointVector(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Trans, const IntegrationPoint &ip,
   const double w, const int ndofs2, const Vector &elfun, Vector &elvect)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int nvdofs = dim*(ndofs1 + ndofs2);

   // Set the integration point in the face and the neighboring element
   Trans.SetAllIntPoints(&ip);

   // Access the neighboring element's integration point
   const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
   const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();

   if (dim == 1)
   {
      nor(0) = 2*eip1.x - 1.0;
   }
   else
   {
      CalcOrtho(Trans.Jacobian(), nor);
   }

   double wLM = 0.0;
   if (ndofs2)
   {
      el2.CalcShape(eip2, shape2);
      el2.CalcDShape(eip2, DSh2);
      CalcInverse(Trans.Elem2->Jacobian(), invJ2);
      Mult(DSh2, invJ2, DS2);
      MultAtB(PMatI2, DS2, Jpt2);
      model->SetMatParam(Trans, eip2);
      model->EvalP(Jpt2, P2);

      double w2 = w / Trans.Elem2->Weight();
      wLM = model->EvalDGWeight(w2, *Trans.Elem2, eip2, Jpt2);
      P2 *= w;
      P2.Mult(nor, tau2);
   }

   el1.CalcShape(eip1, shape1);
   el1.CalcDShape(eip1, DSh1);
   CalcInverse(Trans.Elem1->Jacobian(), invJ1);
   Mult(DSh1, invJ1, DS1);
   MultAtB(PMatI1, DS1, Jpt1);
   model->SetMatParam(Trans, eip1);
   model->EvalP(Jpt1, P1);

   double w1 = w / Trans.Elem1->Weight();
   wLM += model->EvalDGWeight(w1, *Trans.Elem1, eip1, Jpt1);
   P1 *= w;
   P1.Mult(nor, tau1);

   const double jmatcoef = kappa * (nor*nor) * wLM;

   // (1,1) block
   for (int im = 0, i = 0; im < dim; ++im)
      for (int idof = 0; idof < ndofs1; ++idof, ++i)
         elvect(i) += shape1(idof) * tau1(im);

   if (ndofs2 != 0) shape2.Neg();

   if (kappa != 0.0)
   {
      jmat.SetSize(nvdofs);
      jmat = 0.0;
      AssembleJmat(dim, ndofs1, ndofs1, 0, 0, shape1, shape1, jmatcoef, jmat);
      if (ndofs2 != 0)
      {
         AssembleJmat(dim, ndofs1, ndofs2, 0, ndofs1*dim, shape1, shape2, jmatcoef, jmat);
         AssembleJmat(dim, ndofs2, ndofs1, ndofs1*dim, 0, shape2, shape1, jmatcoef, jmat);
         AssembleJmat(dim, ndofs2, ndofs2, ndofs1*dim, ndofs1*dim, shape2, shape2, jmatcoef, jmat);
      }

      // Flatten jmat
      for (int i = 0; i < nvdofs; ++i)
         for (int j = 0; j < i; ++j)
            jmat(j,i) = jmat(i,j);

      // Apply jmat
      for (int i = 0; i < nvdofs; i++)
         for (int j = 0; j < nvdofs; j++)
            elvect(i) -= jmat(i,j) * elfun(j);

      // Dirichlet data, does not depend on the state so it is not in the gradient.
      if (ndofs2 == 0 && uD)
      {
         u_dir.SetSize(dim);
         uD->Eval(u_dir, Trans, ip);
         for (int im = 0, i = 0; im < dim; ++im)
            for (int idof = 0; idof < ndofs1; ++idof, ++i)
               elvect(i) += jmatcoef * shape1(idof) * u_dir(im);
      }
   }

   if (ndofs2 == 0) return;

   // (1,2) block
   for (int im = 0, i = 0; im < dim; ++im)
      for (int idof = 0; idof < ndofs1; ++idof, ++i)
         elvect(i) += shape1(idof) * tau2(im);

   // (2,1) block
   for (int im = 0, i = ndofs1*dim; im < dim; ++im)
      for (int idof = 0; idof < ndofs2; ++idof, ++i)
         elvect(i) += shape2(idof) * tau1(im);

   // (2,2) block
   for (int im = 0, i = ndofs1*dim; im < dim; ++im)
      for (int idof = 0; idof < ndofs2; ++idof, ++i)
         elvect(i) += shape2(idof) * tau2(im);
}

void DGHyperelasticNLFIntegrator::AssembleFaceVector(const FiniteElement &el1,
                                                     const FiniteElement &el2,
                                                     FaceElementTransformations &Trans,
                                                     const Vector &elfun, Vector &elvect)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = (Trans.Elem2No >= 0) ? el2.GetDof() : 0;

   elvect.SetSize(dim*(ndofs1 + ndofs2));
   elvect = 0.0;

   model->SetTransformation(Trans);
   SetSizes(dim, ndofs1, ndofs2, elfun);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int intorder = 2*el1.GetOrder();
      ir = &IntRules.Get(Trans.GetGeometryType(), intorder);
   }

   for (int i = 0; i < ir->GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir->IntPoint(i);
      const double w = ndofs2 ? (ip.weight/2.0) : ip.weight;
      AssemblePointVector(el1, el2, Trans, ip, w, ndofs2, elfun, elvect);
   }

   elvect *= -1.0;
}

void DGHyperelasticNLFIntegrator::AssemblePointGrad(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Tr, const IntegrationPoint &ip,
   const double w, const int ndofs2, DenseMatrix &elmat)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();

   // Set the integration point in the face and the neighboring element
   Tr.SetAllIntPoints(&ip);

   // Access the neighboring element's integration point
   const IntegrationPoint &eip1 = Tr.GetElement1IntPoint();
   const IntegrationPoint &eip2 = Tr.GetElement2IntPoint();

   if (dim == 1)
   {
      nor(0) = 2*eip1.x - 1.0;
   }
   else
   {
      CalcOrtho(Tr.Jacobian(), nor);
   }

   double wLM = 0.0;
   if (ndofs2)
   {
      el2.CalcShape(eip2, shape2);
      el2.CalcDShape(eip2, DSh2);
      CalcInverse(Tr.Elem2->Jacobian(), invJ2);
      Mult(DSh2, invJ2, DS2);
      model->SetMatParam(Tr, eip2);
      MultAtB(PMatI2, DS2, Jpt2);
      model->EvalDmat(dim, ndofs2, DS2, Jpt2, Dmat2);

      double w2 = w / Tr.Elem2->Weight();
      wLM = model->EvalDGWeight(w2, *Tr.Elem2, eip2, Jpt2);
      wnor2.Set(w, nor);
   }

   el1.CalcShape(eip1, shape1);
   el1.CalcDShape(eip1, DSh1);
   CalcInverse(Tr.Elem1->Jacobian(), invJ1);
   Mult(DSh1, invJ1, DS1);
   model->SetMatParam(Tr, eip1);
   MultAtB(PMatI1, DS1, Jpt1);
   model->EvalDmat(dim, ndofs1, DS1, Jpt1, Dmat1);

   double w1 = w / Tr.Elem1->Weight();
   wLM += model->EvalDGWeight(w1, *Tr.Elem1, eip1, Jpt1);
   wnor1.Set(w, nor);

   // The penalty weight is frozen at the current state.
   const double jmatcoef = kappa * (nor*nor) * wLM;

   // (1,1) block
   AssembleBlock(dim, ndofs1, ndofs1, 0, 0, shape1, shape1, jmatcoef, wnor1, Dmat1, elmat, jmat);

   if (ndofs2 == 0) return;
   shape2.Neg();

   // (1,2) block
   AssembleBlock(dim, ndofs1, ndofs2, 0, dim*ndofs1, shape1, shape2, jmatcoef, wnor2, Dmat2, elmat, jmat);

   // (2,1) block
   AssembleBlock(dim, ndofs2, ndofs1, dim*ndofs1, 0, shape2, shape1, jmatcoef, wnor1, Dmat1, elmat, jmat);

   // (2,2) block
   AssembleBlock(dim, ndofs2, ndofs2, dim*ndofs1, dim*ndofs1, shape2, shape2, jmatcoef, wnor2, Dmat2, elmat, jmat);
}

void DGHyperelasticNLFIntegrator::AssembleFaceGrad(const FiniteElement &el1,
                                                   const FiniteElement &el2,
                                                   FaceElementTransformations &Tr,
                                                   const Vector &elfun, DenseMatrix &elmat)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = (Tr.Elem2No >= 0) ? el2.GetDof() : 0;
   const int nvdofs = dim*(ndofs1 + ndofs2);

   elmat.SetSize(nvdofs);
   elmat = 0.0;
   jmat.SetSize(nvdofs);
   jmat = 0.0;

   model->SetTransformation(Tr);
   SetSizes(dim, ndofs1, ndofs2, elfun);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int intorder = 2*el1.GetOrder();
      ir = &IntRules.Get(Tr.GetGeometryType(), intorder);
   }

   for (int i = 0; i < ir->GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir->IntPoint(i);
      const double w = ndofs2 ? (ip.weight/2.0) : ip.weight;
      AssemblePointGrad(el1, el2, Tr, ip, w, ndofs2, elmat);
   }

   AddJmat(jmat, elmat);
}

void DGHyperelasticNLFIntegrator::AssembleQuadratureVector(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &T, const IntegrationPoint &ip,
   const double &iw, const Vector &eltest, Vector &elquad)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = (T.Elem2No >= 0) ? el2.GetDof() : 0;

   elquad.SetSize(dim*(ndofs1 + ndofs2));
   elquad = 0.0;

   model->SetTransformation(T);
   SetSizes(dim, ndofs1, ndofs2, eltest);

   const double w = ndofs2 ? (iw/2.0) : iw;
   AssemblePointVector(el1, el2, T, ip, w, ndofs2, eltest, elquad);

   elquad *= -1.0;
}

void DGHyperelasticNLFIntegrator::AssembleQuadratureGrad(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &T, const IntegrationPoint &ip,
   const double &iw, const Vector &eltest, DenseMatrix &quadmat)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = (T.Elem2No >= 0) ? el2.GetDof() : 0;
   const int nvdofs = dim*(ndofs1 + ndofs2);

   quadmat.SetSize(nvdofs);
   quadmat = 0.0;
   jmat.SetSize(nvdofs);
   jmat = 0.0;

   model->SetTransformation(T);
   SetSizes(dim, ndofs1, ndofs2, eltest);

   const double w = ndofs2 ? (iw/2.0) : iw;
   AssemblePointGrad(el1, el2, T, ip, w, ndofs2, quadmat);

   AddJmat(jmat, quadmat);
}

void HyperelasticNLFIntegratorHR::AssembleElementVector(const FiniteElement &el,
                                                        ElementTransformation &Ttr,
                                                        const Vector &elfun,
                                                        Vector &elvect)
{
   int dof = el.GetDof(), dim = el.GetDim();

   DSh.SetSize(dof, dim);
   DS.SetSize(dof, dim);
   Jrt.SetSize(dim);
   Jpt.SetSize(dim);
   P.SetSize(dim);
   PMatI.UseExternalData(elfun.GetData(), dof, dim);
   elvect.SetSize(dof*dim);
   PMatO.UseExternalData(elvect.GetData(), dof, dim);

   const IntegrationRule *ir = IntRule;
   if (!ir)
   {
      ir = &(IntRules.Get(el.GetGeomType(), 2*el.GetOrder() + 3)); // <---
   }

   elvect = 0.0;
   model->SetTransformation(Ttr);
   for (int i = 0; i < ir->GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir->IntPoint(i);
      Ttr.SetIntPoint(&ip);
      CalcInverse(Ttr.Jacobian(), Jrt);

      el.CalcDShape(ip, DSh);
      Mult(DSh, Jrt, DS);
      MultAtB(PMatI, DS, Jpt);

      model->EvalP(Jpt, P);

      P *= ip.weight * Ttr.Weight();
      AddMultABt(DS, P, PMatO);
   }
}

void HyperelasticNLFIntegratorHR::AssembleElementGrad(const FiniteElement &el,
                                                      ElementTransformation &Ttr,
                                                      const Vector &elfun,
                                                      DenseMatrix &elmat)
{
   int dof = el.GetDof(), dim = el.GetDim();
   Dmat.SetSize(dim * dim, dim * dof);

   DSh.SetSize(dof, dim);
   DS.SetSize(dof, dim);
   Jrt.SetSize(dim);
   Jpt.SetSize(dim);
   PMatI.UseExternalData(elfun.GetData(), dof, dim);
   elmat.SetSize(dof*dim);

   const IntegrationRule *ir = IntRule;
   if (!ir)
   {
      ir = &(IntRules.Get(el.GetGeomType(), 2*el.GetOrder() + 3)); // <---
   }

   elmat = 0.0;
   model->SetTransformation(Ttr);

   for (int i = 0; i < ir->GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir->IntPoint(i);
      Ttr.SetIntPoint(&ip);
      CalcInverse(Ttr.Jacobian(), Jrt);

      el.CalcDShape(ip, DSh);
      Mult(DSh, Jrt, DS);
      MultAtB(PMatI, DS, Jpt);

      model->SetMatParam(Ttr,ip);

      model->EvalDmat(dim, dof, DS, Jpt, Dmat);
      AssembleH(dim, dof, ip.weight * Ttr.Weight(), DS, elmat);
   }
}

void HyperelasticNLFIntegratorHR::AssembleH(const int dim, const int dof, const double w, const DenseMatrix &J, DenseMatrix &elmat)
{
   //Assemble elmat
   for (size_t i = 0; i < dof; i++)
   {
      for (size_t j = 0; j < dim; j++) // Looping over each entry in residual
      {
         const int ij = j * dof + i;

         for (size_t m = 0; m < dof; m++)
         for (size_t n = 0; n < dim; n++) // Looping over derivatives with respect to U
         {
            const int mn = n * dof + m;
            double temp = 0.0;
            for (size_t k = 0; k < dim; k++)
            {
               const int S_jk = k * dim + j;
               temp += Dmat(S_jk, mn) * w * J(i,k);
            }
            elmat(ij, mn) += temp;
         }
      }
   }
}

void HyperelasticNLFIntegratorHR::AssembleQuadratureVector(
   const FiniteElement &el, ElementTransformation &T, const IntegrationPoint &ip,
   const double &iw, const Vector &eltest, Vector &elquad)
{
   int dof = el.GetDof(), dim = el.GetDim();

   DSh.SetSize(dof, dim);
   DS.SetSize(dof, dim);
   Jrt.SetSize(dim);
   Jpt.SetSize(dim);
   P.SetSize(dim);
   PMatI.UseExternalData(const_cast<double *>(eltest.GetData()), dof, dim);
   elquad.SetSize(dof*dim);
   elquad = 0.0;
   PMatO.UseExternalData(elquad.GetData(), dof, dim);

   model->SetTransformation(T);
   T.SetIntPoint(&ip);
   CalcInverse(T.Jacobian(), Jrt);

   el.CalcDShape(ip, DSh);
   Mult(DSh, Jrt, DS);
   MultAtB(PMatI, DS, Jpt);

   model->EvalP(Jpt, P);

   P *= iw * T.Weight();
   AddMultABt(DS, P, PMatO);
}

void HyperelasticNLFIntegratorHR::AssembleQuadratureGrad(
   const FiniteElement &el, ElementTransformation &T, const IntegrationPoint &ip,
   const double &iw, const Vector &eltest, DenseMatrix &quadmat)
{
   int dof = el.GetDof(), dim = el.GetDim();
   Dmat.SetSize(dim * dim, dim * dof);

   DSh.SetSize(dof, dim);
   DS.SetSize(dof, dim);
   Jrt.SetSize(dim);
   Jpt.SetSize(dim);
   PMatI.UseExternalData(const_cast<double *>(eltest.GetData()), dof, dim);
   quadmat.SetSize(dof*dim);
   quadmat = 0.0;

   model->SetTransformation(T);
   T.SetIntPoint(&ip);
   CalcInverse(T.Jacobian(), Jrt);

   el.CalcDShape(ip, DSh);
   Mult(DSh, Jrt, DS);
   MultAtB(PMatI, DS, Jpt);

   model->SetMatParam(T, ip);
   model->EvalDmat(dim, dof, DS, Jpt, Dmat);
   AssembleH(dim, dof, iw * T.Weight(), DS, quadmat);
}

void InterfaceDGHyperelasticNLFIntegrator::SetSizes(const int dim, const int ndofs1, const int ndofs2,
                                                    const Vector &elfun1, const Vector &elfun2)
{
   nor.SetSize(dim);

   shape1.SetSize(ndofs1);
   PMatI1.UseExternalData(const_cast<double *>(elfun1.GetData()), ndofs1, dim);
   DSh1.SetSize(ndofs1, dim);
   DS1.SetSize(ndofs1, dim);
   Jpt1.SetSize(dim);
   invJ1.SetSize(dim);
   P1.SetSize(dim);
   tau1.SetSize(dim);
   wnor1.SetSize(dim);
   Dmat1.SetSize(dim * dim, dim * ndofs1);

   shape2.SetSize(ndofs2);
   PMatI2.UseExternalData(const_cast<double *>(elfun2.GetData()), ndofs2, dim);
   DSh2.SetSize(ndofs2, dim);
   DS2.SetSize(ndofs2, dim);
   Jpt2.SetSize(dim);
   invJ2.SetSize(dim);
   P2.SetSize(dim);
   tau2.SetSize(dim);
   wnor2.SetSize(dim);
   Dmat2.SetSize(dim * dim, dim * ndofs2);
}

// Each side has its own mesh, so both use Elem1. The normal is taken from Tr1.
void InterfaceDGHyperelasticNLFIntegrator::AssemblePointVector(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
   const IntegrationPoint &ip, const double w)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = el2.GetDof();
   const int nvdofs = dim*(ndofs1 + ndofs2);

   Tr1.SetAllIntPoints(&ip);
   Tr2.SetAllIntPoints(&ip);
   const IntegrationPoint &eip1 = Tr1.GetElement1IntPoint();
   const IntegrationPoint &eip2 = Tr2.GetElement1IntPoint();

   if (dim == 1)
   {
      nor(0) = 2*eip1.x - 1.0;
   }
   else
   {
      CalcOrtho(Tr1.Jacobian(), nor);
   }

   el2.CalcShape(eip2, shape2);
   el2.CalcDShape(eip2, DSh2);
   CalcInverse(Tr2.Elem1->Jacobian(), invJ2);
   Mult(DSh2, invJ2, DS2);
   MultAtB(PMatI2, DS2, Jpt2);
   model->SetMatParam(Tr2, eip2);
   model->EvalP(Jpt2, P2);

   double w2 = w / Tr2.Elem1->Weight();
   double wLM = model->EvalDGWeight(w2, *Tr2.Elem1, eip2, Jpt2);
   P2 *= w;
   P2.Mult(nor, tau2);

   el1.CalcShape(eip1, shape1);
   el1.CalcDShape(eip1, DSh1);
   CalcInverse(Tr1.Elem1->Jacobian(), invJ1);
   Mult(DSh1, invJ1, DS1);
   MultAtB(PMatI1, DS1, Jpt1);
   model->SetMatParam(Tr1, eip1);
   model->EvalP(Jpt1, P1);

   double w1 = w / Tr1.Elem1->Weight();
   wLM += model->EvalDGWeight(w1, *Tr1.Elem1, eip1, Jpt1);
   P1 *= w;
   P1.Mult(nor, tau1);

   const double jmatcoef = kappa * (nor*nor) * wLM;

   // (1,1) block
   for (int im = 0, i = 0; im < dim; ++im)
      for (int idof = 0; idof < ndofs1; ++idof, ++i)
         elvect_all(i) += shape1(idof) * tau1(im);

   shape2.Neg();

   jmat.SetSize(nvdofs);
   jmat = 0.0;
   DGHyperelasticNLFIntegrator::AssembleJmat(dim, ndofs1, ndofs1, 0, 0, shape1, shape1, jmatcoef, jmat);
   DGHyperelasticNLFIntegrator::AssembleJmat(dim, ndofs1, ndofs2, 0, ndofs1*dim, shape1, shape2, jmatcoef, jmat);
   DGHyperelasticNLFIntegrator::AssembleJmat(dim, ndofs2, ndofs1, ndofs1*dim, 0, shape2, shape1, jmatcoef, jmat);
   DGHyperelasticNLFIntegrator::AssembleJmat(dim, ndofs2, ndofs2, ndofs1*dim, ndofs1*dim, shape2, shape2, jmatcoef, jmat);

   // Flatten jmat
   for (int i = 0; i < nvdofs; ++i)
      for (int j = 0; j < i; ++j)
         jmat(j,i) = jmat(i,j);

   // Apply jmat
   for (int i = 0; i < nvdofs; i++)
      for (int j = 0; j < nvdofs; j++)
         elvect_all(i) -= jmat(i,j) * elfun_all(j);

   // (1,2) block
   for (int im = 0, i = 0; im < dim; ++im)
      for (int idof = 0; idof < ndofs1; ++idof, ++i)
         elvect_all(i) += shape1(idof) * tau2(im);

   // (2,1) block
   for (int im = 0, i = ndofs1*dim; im < dim; ++im)
      for (int idof = 0; idof < ndofs2; ++idof, ++i)
         elvect_all(i) += shape2(idof) * tau1(im);

   // (2,2) block
   for (int im = 0, i = ndofs1*dim; im < dim; ++im)
      for (int idof = 0; idof < ndofs2; ++idof, ++i)
         elvect_all(i) += shape2(idof) * tau2(im);
}

void InterfaceDGHyperelasticNLFIntegrator::AssemblePointGrad(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
   const IntegrationPoint &ip, const double w)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = el2.GetDof();

   Tr1.SetAllIntPoints(&ip);
   Tr2.SetAllIntPoints(&ip);
   const IntegrationPoint &eip1 = Tr1.GetElement1IntPoint();
   const IntegrationPoint &eip2 = Tr2.GetElement1IntPoint();

   if (dim == 1)
   {
      nor(0) = 2*eip1.x - 1.0;
   }
   else
   {
      CalcOrtho(Tr1.Jacobian(), nor);
   }

   el2.CalcShape(eip2, shape2);
   el2.CalcDShape(eip2, DSh2);
   CalcInverse(Tr2.Elem1->Jacobian(), invJ2);
   Mult(DSh2, invJ2, DS2);
   model->SetMatParam(Tr2, eip2);
   MultAtB(PMatI2, DS2, Jpt2);
   model->EvalDmat(dim, ndofs2, DS2, Jpt2, Dmat2);

   double w2 = w / Tr2.Elem1->Weight();
   double wLM = model->EvalDGWeight(w2, *Tr2.Elem1, eip2, Jpt2);
   wnor2.Set(w, nor);

   el1.CalcShape(eip1, shape1);
   el1.CalcDShape(eip1, DSh1);
   CalcInverse(Tr1.Elem1->Jacobian(), invJ1);
   Mult(DSh1, invJ1, DS1);
   model->SetMatParam(Tr1, eip1);
   MultAtB(PMatI1, DS1, Jpt1);
   model->EvalDmat(dim, ndofs1, DS1, Jpt1, Dmat1);

   double w1 = w / Tr1.Elem1->Weight();
   wLM += model->EvalDGWeight(w1, *Tr1.Elem1, eip1, Jpt1);
   wnor1.Set(w, nor);

   const double jmatcoef = kappa * (nor*nor) * wLM;

   // (1,1) block
   DGHyperelasticNLFIntegrator::AssembleBlock(dim, ndofs1, ndofs1, 0, 0, shape1, shape1, jmatcoef, wnor1, Dmat1, elmat_all, jmat);

   shape2.Neg();

   // (1,2) block
   DGHyperelasticNLFIntegrator::AssembleBlock(dim, ndofs1, ndofs2, 0, dim*ndofs1, shape1, shape2, jmatcoef, wnor2, Dmat2, elmat_all, jmat);

   // (2,1) block
   DGHyperelasticNLFIntegrator::AssembleBlock(dim, ndofs2, ndofs1, dim*ndofs1, 0, shape2, shape1, jmatcoef, wnor1, Dmat1, elmat_all, jmat);

   // (2,2) block
   DGHyperelasticNLFIntegrator::AssembleBlock(dim, ndofs2, ndofs2, dim*ndofs1, dim*ndofs1, shape2, shape2, jmatcoef, wnor2, Dmat2, elmat_all, jmat);
}

void InterfaceDGHyperelasticNLFIntegrator::SplitVector(const int dim, const int ndofs1, const int ndofs2,
                                                       Vector &elvect1, Vector &elvect2)
{
   elvect_all *= -1.0;
   elvect1.SetSize(dim*ndofs1);
   elvect2.SetSize(dim*ndofs2);
   for (int i = 0; i < dim*ndofs1; i++) elvect1(i) = elvect_all(i);
   for (int i = 0; i < dim*ndofs2; i++) elvect2(i) = elvect_all(dim*ndofs1 + i);
}

void InterfaceDGHyperelasticNLFIntegrator::SplitMatrix(const int dim, const int ndofs1, const int ndofs2,
                                                       Array2D<DenseMatrix*> &elmats)
{
   assert(elmats.NumRows() == 2 && elmats.NumCols() == 2);
   for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++) assert(elmats(i,j));

   DGHyperelasticNLFIntegrator::AddJmat(jmat, elmat_all);

   elmats(0,0)->SetSize(dim*ndofs1);
   elmats(0,0)->CopyMN(elmat_all, dim*ndofs1, dim*ndofs1, 0, 0);
   elmats(0,1)->SetSize(dim*ndofs1, dim*ndofs2);
   elmats(0,1)->CopyMN(elmat_all, dim*ndofs1, dim*ndofs2, 0, dim*ndofs1);
   elmats(1,0)->SetSize(dim*ndofs2, dim*ndofs1);
   elmats(1,0)->CopyMN(elmat_all, dim*ndofs2, dim*ndofs1, dim*ndofs1, 0);
   elmats(1,1)->SetSize(dim*ndofs2);
   elmats(1,1)->CopyMN(elmat_all, dim*ndofs2, dim*ndofs2, dim*ndofs1, dim*ndofs1);
}

void InterfaceDGHyperelasticNLFIntegrator::AssembleInterfaceVector(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
   const Vector &elfun1, const Vector &elfun2,
   Vector &elvect1, Vector &elvect2)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = el2.GetDof();
   const int nvdofs = dim*(ndofs1 + ndofs2);

   elfun_all.SetSize(nvdofs);
   elfun_all.SetVector(elfun1, 0);
   elfun_all.SetVector(elfun2, dim*ndofs1);
   elvect_all.SetSize(nvdofs);
   elvect_all = 0.0;

   SetSizes(dim, ndofs1, ndofs2, elfun1, elfun2);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int intorder = 2*max(el1.GetOrder(), el2.GetOrder()) + 3;
      ir = &IntRules.Get(Tr1.GetGeometryType(), intorder);
   }

   for (int i = 0; i < ir->GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir->IntPoint(i);
      AssemblePointVector(el1, el2, Tr1, Tr2, ip, ip.weight/2.0);
   }

   SplitVector(dim, ndofs1, ndofs2, elvect1, elvect2);
}

void InterfaceDGHyperelasticNLFIntegrator::AssembleInterfaceGrad(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
   const Vector &elfun1, const Vector &elfun2, Array2D<DenseMatrix*> &elmats)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = el2.GetDof();
   const int nvdofs = dim*(ndofs1 + ndofs2);

   elmat_all.SetSize(nvdofs);
   elmat_all = 0.0;
   jmat.SetSize(nvdofs);
   jmat = 0.0;

   SetSizes(dim, ndofs1, ndofs2, elfun1, elfun2);

   const IntegrationRule *ir = IntRule;
   if (ir == NULL)
   {
      int intorder = 2*max(el1.GetOrder(), el2.GetOrder()) + 3;
      ir = &IntRules.Get(Tr1.GetGeometryType(), intorder);
   }

   for (int i = 0; i < ir->GetNPoints(); i++)
   {
      const IntegrationPoint &ip = ir->IntPoint(i);
      AssemblePointGrad(el1, el2, Tr1, Tr2, ip, ip.weight/2.0);
   }

   SplitMatrix(dim, ndofs1, ndofs2, elmats);
}

void InterfaceDGHyperelasticNLFIntegrator::AssembleQuadratureVector(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
   const IntegrationPoint &ip, const double &iw,
   const Vector &eltest1, const Vector &eltest2, Vector &elquad1, Vector &elquad2)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = el2.GetDof();
   const int nvdofs = dim*(ndofs1 + ndofs2);

   elfun_all.SetSize(nvdofs);
   elfun_all.SetVector(eltest1, 0);
   elfun_all.SetVector(eltest2, dim*ndofs1);
   elvect_all.SetSize(nvdofs);
   elvect_all = 0.0;

   SetSizes(dim, ndofs1, ndofs2, eltest1, eltest2);

   AssemblePointVector(el1, el2, Tr1, Tr2, ip, iw/2.0);

   SplitVector(dim, ndofs1, ndofs2, elquad1, elquad2);
}

void InterfaceDGHyperelasticNLFIntegrator::AssembleQuadratureGrad(
   const FiniteElement &el1, const FiniteElement &el2,
   FaceElementTransformations &Tr1, FaceElementTransformations &Tr2,
   const IntegrationPoint &ip, const double &iw,
   const Vector &eltest1, const Vector &eltest2, Array2D<DenseMatrix*> &quadmats)
{
   const int dim = el1.GetDim();
   const int ndofs1 = el1.GetDof();
   const int ndofs2 = el2.GetDof();
   const int nvdofs = dim*(ndofs1 + ndofs2);

   elmat_all.SetSize(nvdofs);
   elmat_all = 0.0;
   jmat.SetSize(nvdofs);
   jmat = 0.0;

   SetSizes(dim, ndofs1, ndofs2, eltest1, eltest2);

   AssemblePointGrad(el1, el2, Tr1, Tr2, ip, iw/2.0);

   SplitMatrix(dim, ndofs1, ndofs2, quadmats);
}

} // namespace mfem
