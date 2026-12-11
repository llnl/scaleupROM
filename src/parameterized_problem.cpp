// Copyright 2023 Lawrence Livermore National Security, LLC. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#include "parameterized_problem.hpp"
#include "input_parser.hpp"
#include <cmath>

using namespace mfem;
using namespace std;

namespace function_factory
{

namespace poisson0
{

double k, offset;

double rhs(const Vector &x, double t)
{
   double tmp = 0.0;
   for (int d = 0; d < x.Size(); d++)
      tmp += x(d);
   tmp *= poisson0::k;
   tmp += poisson0::offset;
   return sin(2.0 * pi * tmp);
}

}  // namespace poisson0

namespace poisson_component
{

Vector k(3), bdr_k(3);
double offset, bdr_offset;
double bdr_idx;

double bdr(const Vector &x, double t)
{
   assert(bdr_k.Size() >= x.Size());
   double tmp = 0.0;
   for (int d = 0; d < x.Size(); d++)
      tmp += poisson_component::bdr_k(d) * x(d);
   tmp += poisson_component::bdr_offset;
   return sin(2.0 * pi * tmp);
}

double rhs(const Vector &x, double t)
{
   assert(k.Size() >= x.Size());
   double tmp = 0.0;
   for (int d = 0; d < x.Size(); d++)
      tmp += poisson_component::k(d) * x(d);
   tmp += poisson_component::offset;
   return sin(2.0 * pi * tmp);
}

}  // namespace poisson_component

namespace poisson_spiral
{

double L, Lw, k, s;

double rhs(const Vector &x, double t)
{
   double r = 0.0;
   for (int d = 0; d < x.Size(); d++) r += (x(d) - 0.5 * L) * (x(d) - 0.5 * L);
   r = sqrt(r);

   double theta = atan2(x(1) - 0.5 * L, x(0) - 0.5 * L);
   if (theta < 0.0) theta += 2.0 * pi; // in [0, 2*pi]

   // r = theta * 0.6 * L / (2.0 * pi * N);
   const double slope = s * L / (2.0 * pi * N);
   double tmp = r - slope * (theta - 2.0 * pi);
   double dist = abs(tmp);
   for (int n = 0; n < N; n++)
   {
      tmp -= 2.0 * pi * slope;
      dist = min(dist, abs(tmp));
   }

   return exp( - 0.5 * dist * dist / Lw / Lw ) * cos( 2.0 * pi *  k * dist );
}

}  // namespace poisson_spiral

namespace flow_problem
{

double nu;
double del_u;
Vector x0;

void dir(const Vector &x, Vector &y)
{
   const int dim = x.Size();
   y.SetSize(dim);
   y = x;

   assert(x0.Size() == dim);
   y -= x0;
}

void flux(const Vector &x, Vector &y)
{
   dir(x, y);
   y *= del_u;
}

namespace channel_flow
{

double L, U, x0;

void ubdr(const Vector &x, double t, Vector &y)
{
   const int dim = x.Size();
   y.SetSize(dim);
   y = 0.0;

   double yc = (x(1) - x0) / L;
   y(0) = U * (1.0 - 4.0 * yc * yc);
}

}  // namespace channel_flow

namespace component_flow
{

Vector u0, du, offsets;
DenseMatrix k;

void ubdr(const Vector &x, double t, Vector &y)
{
   const int dim = x.Size();
   y.SetSize(dim);
   
   for (int i = 0; i < dim; i++)
   {
      double kx = 0.0;
      for (int j = 0; j < dim; j++) kx += k(j, i) * x(j);
      kx -= offsets(i);
      kx *= 2.0 * function_factory::pi;
      y(i) = u0(i) + du(i) * sin(kx);
   }

   // ensure incompressibility.
   Vector del_flux(dim);
   flow_problem::flux(x, del_flux);
   y -= del_flux;
}

}  // namespace component_flow

namespace backward_facing_step
{

double u0, y0, y1;
Vector amp, ky, freq, t_offset;

void ubdr(const Vector &x, double t, Vector &y)
{
   const int dim = x.Size();
   y.SetSize(dim);
   y = 0.0;

   double ygap = (y1 - y0);
   y(0) = - u0 * 4.0 / ygap / ygap * (y0 - x(1)) * (y1 - x(1));

   for (int m = 0; m < amp.Size(); m++)
   {
      if (amp(m) == 0.0) continue;

      y(1) += amp(m) * sin(pi * ky(m) * (x(1) - y0) / ygap)
                     * sin(2. * pi * (freq(m) * t + t_offset(m)));
   }
}

void uic(const Vector &x, double t, Vector &y)
{
   const int dim = x.Size();
   y.SetSize(dim);
   y = 0.0;

   double ygap = (y1 - y0);
   y(0) = (x(1) < y0) ? 0.0 : - u0 * 4.0 / ygap / ygap * (y0 - x(1)) * (y1 - x(1));
}

void pic(const Vector &x, double t, Vector &y)
{
   y.SetSize(1);
   y = 0.0;
}

}  // namespace backward_facing_step

namespace lid_driven_cavity
{

double u0, L;

void ubdr(const Vector &x, double t, Vector &y)
{
   const int dim = x.Size();
   y.SetSize(dim);
   y = 0.0;

   y(0) = 4.0 / L / L * u0 * x(0) * (L - x(0));
}

}  // namespace lid_driven_cavity

namespace periodic_flow_past_array
{

Vector f;

void force(const Vector &x, double t, Vector &y)
{
   const int dim = x.Size();
   y.SetSize(dim);
   y = f;
}

}  // namespace periodic_flow_past_array

} // namespace flow_problem

namespace linelast_problem
{

double _lambda;
double _mu;

double lambda(const Vector &x, double t){return _lambda;};
double mu(const Vector &x, double t){return _mu;};

}

namespace linelast_disp
{

double rdisp_f;

void init_disp(const Vector &x, double t, Vector &u)
{
   u = 0.0;
   u(u.Size()-1) = -0.2*x(0)*rdisp_f;
}

void init_disp_lcantilever(const Vector &x, double t, Vector &u)
{
   u = 0.0;
   u(u.Size()-1) = -0.2*(x(u.Size()-1) - 5.0)*rdisp_f;
}

}  // namespace linelast_disp

namespace linelast_force
{

double rforce_f;

void tip_force(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(f.Size()-1) = -1.0e-2* rforce_f;
}

}  // namespace linelast_force

namespace linelast_frame_wind
{

double qwind_f;
double density;
double g;

void gravity_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(f.Size()-1) = -density * g;
}

void wind_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(0) = qwind_f;
}

void dirichlet(const Vector &x, double t, Vector &u)
{
   u = 0.0;
}

}  // namespace linelast_frame_wind

namespace linelast_frame_loadcase
{
double density;
double g;
double trib;
double q_dead;
double q_roof_dead;
double q_imposed;
double floor_pattern;
double pattern_bay;
double pattern_level;
double q_wind;
double wind_model;
double wind_dir;
double cpi;
double s_k;
double snow_case;
double snow_step;
double lat_coeff;
double lat_weight;
double lat_k;

namespace
{

// Lower roof abutting a taller construction, where snow drifts.
struct SnowStep
{
   double x;      // x of the step wall
   double y;      // level of the lower roof surface
   double dir;    // +1 if the lower roof extends to +x of the step, -1 otherwise
   double h;      // step height
   double b1;     // upper roof width
   double b2;     // lower roof width
};

// Building envelope and site data, read from frame_loadcase/ in the input file.
struct FrameGeometry
{
   double x_min, x_max;       // in-plane extent of the envelope
   double height;             // roof height h
   double length;             // out-of-plane building length
   double bay_width, storey_height, x_grid0;
   double bent_dist;          // distance of this bent from the windward gable (90 deg wind)
   double z0, zmin;           // roughness length and minimum height of the log law
   double alpha, zg;          // exponent and gradient height of the power law
   double snow_mu1, snow_gamma;
   std::vector<SnowStep> snow_steps;
};
FrameGeometry geom;

enum WindModel { UNIFORM = 0, LOG_LAW = 1, POWER_LAW = 2 };
enum class Facade { WEST, EAST };
enum class WallRole { WINDWARD, LEEWARD, SIDE };

int Round(const double v) { return static_cast<int>(std::round(v)); }

// Linear interpolation of y over x in [x0, x1], held constant outside.
double Lerp(const double x, const double x0, const double x1, const double y0, const double y1)
{
   const double s = std::min(1.0, std::max(0.0, (x - x0) / (x1 - x0)));
   return y0 + s * (y1 - y0);
}

int Direction() { return Round(wind_dir); }  // 0: wind blows +x, 180: -x, 90: out of plane

double AlongWind()
{
   return (Direction() == 90) ? geom.length : geom.x_max - geom.x_min;
}

double Crosswind()
{
   return (Direction() == 90) ? geom.x_max - geom.x_min : geom.length;
}

double Gust() { return (Round(wind_model) == POWER_LAW) ? 0.85 : 1.0; }

// Exposure factor, c0 = kI = 1.
double ExposureLogLaw(double z)
{
   z = std::max(z, geom.zmin);
   const double kr = 0.19 * std::pow(geom.z0 / 0.05, 0.07);
   const double lnz = std::log(z / geom.z0);
   return (1.0 + 7.0 / lnz) * kr * kr * lnz * lnz;
}

// Reference height of the windward wall.
double ReferenceHeight(const double z)
{
   const double h = geom.height, b = Crosswind();
   if (h <= b) return h;
   if (z <= b) return b;
   if (z >= h - b) return h;
   return z;
}

// Velocity pressure exposure coefficient.
double ExposurePowerLaw(double z)
{
   z = std::max(z, 4.572);
   return 2.01 * std::pow(z / geom.zg, 2.0 / geom.alpha);
}

// Velocity pressure on the windward wall at height z, scaled so that q(h) = q_wind.
double WindwardQ(const double z)
{
   switch (Round(wind_model))
   {
      case LOG_LAW:   return q_wind * ExposureLogLaw(ReferenceHeight(z)) / ExposureLogLaw(geom.height);
      case POWER_LAW: return q_wind * ExposurePowerLaw(z) / ExposurePowerLaw(geom.height);
      default:        return q_wind;
   }
}

WallRole Role(const Facade f)
{
   if (Direction() == 90) return WallRole::SIDE;
   const bool west_windward = (Direction() == 0);
   return ((f == Facade::WEST) == west_windward) ? WallRole::WINDWARD : WallRole::LEEWARD;
}

// Wall pressure coefficients, with the lack-of-correlation factor on the windward and leeward walls.
double WallCpLogLaw(const WallRole role)
{
   if (role == WallRole::SIDE)
   {
      const double e = std::min(Crosswind(), 2.0 * geom.height);
      if (geom.bent_dist < e / 5.0) return -1.2;   // zone A
      return (geom.bent_dist < e) ? -0.8 : -0.5;   // zones B, C
   }
   const double hd = geom.height / AlongWind();
   double cpe;
   if (role == WallRole::WINDWARD)
      cpe = (hd <= 1.0) ? Lerp(hd, 0.25, 1.0, 0.7, 0.8) : 0.8;
   else
      cpe = (hd <= 1.0) ? Lerp(hd, 0.25, 1.0, -0.3, -0.5) : Lerp(hd, 1.0, 5.0, -0.5, -0.7);
   return cpe * Lerp(hd, 1.0, 5.0, 0.85, 1.0);
}

// Wall pressure coefficients.
double WallCpPowerLaw(const WallRole role)
{
   if (role == WallRole::WINDWARD) return 0.8;
   if (role == WallRole::SIDE) return -0.7;
   const double lb = AlongWind() / Crosswind();
   return (lb <= 2.0) ? Lerp(lb, 1.0, 2.0, -0.5, -0.3) : Lerp(lb, 2.0, 4.0, -0.3, -0.2);
}

// Net pressure on a wall at height z, positive towards the surface.
double WallPressure(const Facade f, const double z)
{
   const WallRole role = Role(f);
   if (Round(wind_model) == UNIFORM)
      return (role == WallRole::WINDWARD) ? q_wind : 0.0;

   const double q = (role == WallRole::WINDWARD) ? WindwardQ(z) : q_wind;
   const double cp = (Round(wind_model) == LOG_LAW) ? WallCpLogLaw(role) : WallCpPowerLaw(role);
   return q * Gust() * cp - q_wind * cpi;
}

// Along-wind distance of a roof point from the windward edge.
double RoofDistance(const double x)
{
   switch (Direction())
   {
      case 0:   return x - geom.x_min;
      case 180: return geom.x_max - x;
      default:  return geom.bent_dist;
   }
}

// Flat roof with sharp eaves; an interior bent sees zones G, H, I.
double RoofCpLogLaw(const double d)
{
   const double e = std::min(Crosswind(), 2.0 * geom.height);
   if (d < e / 10.0) return -1.2;
   return (d < e / 2.0) ? -0.7 : -0.2;
}

// Roof pressure coefficients (theta < 10 deg), interpolated in h/L.
double RoofCpPowerLaw(const double d)
{
   const double h = geom.height;
   const double low = (d < h) ? -0.9 : ((d < 2.0 * h) ? -0.5 : -0.3);   // h/L <= 0.5
   const double high = (d < 0.5 * h) ? -1.3 : -0.7;                      // h/L >= 1.0
   return Lerp(h / AlongWind(), 0.5, 1.0, low, high);
}

double RoofWindPressure(const double x)
{
   if (Round(wind_model) == UNIFORM) return 0.0;
   const double d = RoofDistance(x);
   const double cp = (Round(wind_model) == LOG_LAW) ? RoofCpLogLaw(d) : RoofCpPowerLaw(d);
   return q_wind * Gust() * cp - q_wind * cpi;
}

// Drifted snow coefficient on the lower roof, 0 outside the drift.
double DriftCoefficient(const SnowStep &step, const Vector &x)
{
   if (std::abs(x(1) - step.y) > 0.5) return 0.0;
   const double d = step.dir * (x(0) - step.x);
   const double ls = std::min(std::max(2.0 * step.h, 5.0), 15.0);
   if ((d < 0.0) || (d > ls)) return 0.0;

   const double mu_w = std::min(std::max((step.b1 + step.b2) / (2.0 * step.h), 0.8),
                                std::min(4.0, geom.snow_gamma * step.h / s_k));
   return geom.snow_mu1 + (mu_w - geom.snow_mu1) * (1.0 - d / ls);
}

// snow_case 0: none, 1: undrifted, 2: drifted at every step, 3: drifted at step snow_step only.
double SnowLoad(const Vector &x)
{
   const int sc = Round(snow_case);
   if ((sc == 0) || (s_k == 0.0)) return 0.0;

   double mu = geom.snow_mu1;
   for (int i = 0; (sc >= 2) && (i < geom.snow_steps.size()); i++)
      if ((sc == 2) || (i == Round(snow_step)))
         mu = std::max(mu, DriftCoefficient(geom.snow_steps[i], x));
   return mu * s_k;
}

int Level(const double y) { return Round(y / geom.storey_height); }

// Floor patterns of the imposed load.
double FloorPattern(const Vector &x)
{
   const int bay = static_cast<int>(std::floor((x(0) - geom.x_grid0) / geom.bay_width));
   const int level = Level(x(1));
   switch (Round(floor_pattern))
   {
      case 1:  return ((bay + level) % 2 == 0) ? 1.0 : 0.0;   // checkerboard
      case 2:  return ((bay + level) % 2 != 0) ? 1.0 : 0.0;   // complementary checkerboard
      case 3:  return (bay % 2 == 0) ? 1.0 : 0.0;             // alternate bays
      case 4:  return (bay % 2 != 0) ? 1.0 : 0.0;
      case 5:  return ((bay == Round(pattern_bay)) || (bay == Round(pattern_bay) + 1)) ? 1.0 : 0.0;
      case 6:  return ((bay == Round(pattern_bay)) && (level == Round(pattern_level))) ? 1.0 : 0.0;
      default: return 1.0;                                     // all bays
   }
}

// Storey forces F_i ~ z_i^k (k = 1 for an equivalent lateral force, k = 0 for notional loads),
// normalized so the base shear is lat_coeff times the floor weight for equal floors.
double LateralLoad(const double z)
{
   const int n = std::max(1, Level(geom.height));
   double sum = 0.0;
   for (int i = 1; i <= n; i++)
      sum += std::pow(static_cast<double>(i) / n, lat_k);
   return lat_coeff * lat_weight * trib * (n / sum) * std::pow(z / geom.height, lat_k);
}

Facade SoffitFacade(const double x)
{
   return (x < 0.5 * (geom.x_min + geom.x_max)) ? Facade::WEST : Facade::EAST;
}

}  // anonymous namespace

void LoadFrameGeometry()
{
   const std::string p = "frame_loadcase/";
   geom.x_min = config.GetOption<double>(p + "geometry/x_min", -6.2);
   geom.x_max = config.GetOption<double>(p + "geometry/x_max", 25.0);
   geom.height = config.GetOption<double>(p + "geometry/height", 17.0);
   geom.length = config.GetOption<double>(p + "geometry/length", 31.2);
   geom.bay_width = config.GetOption<double>(p + "geometry/bay_width", 6.2);
   geom.storey_height = config.GetOption<double>(p + "geometry/storey_height", 4.2);
   geom.x_grid0 = config.GetOption<double>(p + "geometry/x_grid0", -6.2);
   geom.bent_dist = config.GetOption<double>(p + "geometry/bent_dist", 12.4);
   geom.z0 = config.GetOption<double>(p + "site/z0", 0.3);
   geom.zmin = config.GetOption<double>(p + "site/zmin", 5.0);
   geom.alpha = config.GetOption<double>(p + "site/alpha", 9.5);
   geom.zg = config.GetOption<double>(p + "site/zg", 274.32);
   geom.snow_mu1 = config.GetOption<double>(p + "site/snow_mu1", 0.8);
   geom.snow_gamma = config.GetOption<double>(p + "site/snow_gamma", 2000.0);

   geom.snow_steps.clear();
   YAML::Node steps = config.FindNode(p + "snow_steps");
   for (int i = 0; steps && (i < steps.size()); i++)
      geom.snow_steps.push_back({config.GetRequiredOptionFromDict<double>("x", steps[i]),
                                 config.GetRequiredOptionFromDict<double>("y", steps[i]),
                                 config.GetRequiredOptionFromDict<double>("dir", steps[i]),
                                 config.GetRequiredOptionFromDict<double>("h", steps[i]),
                                 config.GetRequiredOptionFromDict<double>("b1", steps[i]),
                                 config.GetRequiredOptionFromDict<double>("b2", steps[i])});
}

void self_weight(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(f.Size()-1) = -density * g;
}

void west_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(0) = trib * WallPressure(Facade::WEST, x(1));
}

void east_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(0) = -trib * WallPressure(Facade::EAST, x(1));
}

void roof_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(0) = LateralLoad(x(1));
   f(1) = -trib * (RoofWindPressure(x(0)) + q_roof_dead + SnowLoad(x));
}

void soffit_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(1) = trib * WallPressure(SoffitFacade(x(0)), x(1));
}

void floor_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   if (Level(x(1)) < 1) return;   // slab on grade carries its load directly to the ground
   f(0) = LateralLoad(x(1));
   f(1) = -trib * (q_dead + q_imposed * FloorPattern(x));
}

}  // namespace linelast_frame_loadcase

namespace advdiff_problem
{

bool analytic_flow;
FlowProblem *flow_problem;

namespace advdiff_flow_past_array
{

double q0, dq, qoffset;
Vector qk;

double qbdr(const Vector &x, double t)
{
   assert(qk.Size() >= x.Size());
   double tmp = 0.0;
   for (int d = 0; d < x.Size(); d++)
      tmp += advdiff_flow_past_array::qk(d) * x(d);
   tmp += advdiff_flow_past_array::qoffset;
   return advdiff_flow_past_array::q0 + advdiff_flow_past_array::dq * sin(2.0 * pi * tmp);
}

}  // namespace advdiff_flow_past_array

}  // namespace advdiff_problem

namespace linelast_cwtrain
{
   // Probabilities
   double lx;
   double ly;
   double rx;
   double ry;
   double dx;
   double dy;
   double ux;
   double uy;
   double bx;
   double by;
   double lz;
   double rz;
   double dz;
   double uz;
   double ix;
   double iy;
   double iz;
   double ox;
   double oy;
   double oz;

   // Constant force
   double l_ux;
   double l_uy;
   double r_fx;
   double r_fy;
   double u_fx;
   double u_fy;
   double d_fx;
   double d_fy;
   double b_fx;
   double b_fy;
   double l_uz;
   double r_fz;
   double u_fz;
   double d_fz;
   double i_fx;
   double i_fy;
   double i_fz;
   double o_fx;
   double o_fy;
   double o_fz;

   // Amplitudes
   double xu_amp;
   double xf_amp;
   double yu_amp;
   double yf_amp;
   double zu_amp;
   double zf_amp;
   double bxf_amp;
   double byf_amp;

   // Frequencies
   double xu_freq;
   double xf_freq;
   double yu_freq;
   double yf_freq;
   double zu_freq;
   double zf_freq;
   double bxf_freq;
   double byf_freq;

   // Sine offsets
   double xu_offset;
   double xf_offset;
   double yu_offset;
   double yf_offset;
   double zu_offset;
   double zf_offset;
   double bxf_offset;
   double byf_offset;

double perturb_func(const double x, const double amp, const double freq, const double offset)
{
   return amp * sin(pi * freq *( x / 3.0 + 2 * offset) );
}

void left_disp(const Vector &x, double t, Vector &u)
{
   if (lx >= 0.5)
      u(0) = l_ux + perturb_func(x(0), xu_amp, xu_freq, xu_offset);
   if (ly >= 0.5)
      u(1) = l_uy + perturb_func(x(1), yu_amp, yu_freq, yu_offset);
   if ((x.Size() == 3) && (lz >= 0.5))
      u(2) = l_uz + perturb_func(x(2), zu_amp, zu_freq, zu_offset);
}

void right_disp(const Vector &x, double t, Vector &u)
{
   if (rx >= 0.5)
      u(0) = r_fx + perturb_func(x(0), xf_amp, xf_freq, xf_offset);
   if (ry >= 0.5)
      u(1) = r_fy + perturb_func(x(1), yf_amp, yf_freq, yf_offset);
   if ((x.Size() == 3) && (rz >= 0.5))
      u(2) = r_fz + perturb_func(x(2), zf_amp, zf_freq, zf_offset);
}

void up_disp(const Vector &x, double t, Vector &u)
{
   if (ux >= 0.5)
      u(0) = u_fx + perturb_func(x(0), xf_amp, xf_freq, xf_offset);
   if (uy >= 0.5)
      u(1) = u_fy + perturb_func(x(1), yf_amp, yf_freq, yf_offset);
   if ((x.Size() == 3) && (uz >= 0.5))
      u(2) = u_fz + perturb_func(x(2), zf_amp, zf_freq, zf_offset);
}

void down_disp(const Vector &x, double t, Vector &u)
{
   if (dx >= 0.5)
      u(0) = d_fx + perturb_func(x(0), xf_amp, xf_freq, xf_offset);
   if (dy >= 0.5)
      u(1) = d_fy + perturb_func(x(1), yf_amp, yf_freq, yf_offset);
   if ((x.Size() == 3) && (dz >= 0.5))
      u(2) = d_fz + perturb_func(x(2), zf_amp, zf_freq, zf_offset);
}

void in_disp(const Vector &x, double t, Vector &u)
{
   if (ix >= 0.5)
      u(0) = i_fx + perturb_func(x(0), xf_amp, xf_freq, xf_offset);
   if (iy >= 0.5)
      u(1) = i_fy + perturb_func(x(1), yf_amp, yf_freq, yf_offset);
   if (iz >= 0.5)
      u(2) = i_fz + perturb_func(x(2), zf_amp, zf_freq, zf_offset);
}

void out_disp(const Vector &x, double t, Vector &u)
{
   if (ox >= 0.5)
      u(0) = o_fx + perturb_func(x(0), xf_amp, xf_freq, xf_offset);
   if (oy >= 0.5)
      u(1) = o_fy + perturb_func(x(1), yf_amp, yf_freq, yf_offset);
   if (oz >= 0.5)
      u(2) = o_fz + perturb_func(x(2), zf_amp, zf_freq, zf_offset);
}

void body_force(const Vector &x, double t, Vector &u)
{
   if (bx >= 0.5)
      u(0) = b_fx + perturb_func(x(0), bxf_amp, bxf_freq, bxf_offset);
   if (by >= 0.5)
      u(1) = b_fy + perturb_func(x(1), byf_amp, byf_freq, byf_offset);
}

}  // namespace linelast_cwtrain

namespace linelast_cwtrain_bend
{

double force_n;
double force_s;
double force_m;
double force_c = 0.0;
int load_axis = 0;

void end_load(const Vector &x, double t, Vector &f)
{
   // axial force and moment about the center of the face, plus shear.
   const int n = load_axis, s = 1 - n;
   f = 0.0;
   f(n) = force_n + force_m * (x(s) - force_c);
   f(s) = force_s;
}

}  // namespace linelast_cwtrain_bend

namespace linelast_octet
{

double disp_z;
double force_z;
double density;
double g;

void disp_z_bc(const Vector &x, double t, Vector &u)
{
   u = 0.0;
   u(2) = -disp_z;
}

void force_z_bc(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(2) = -force_z;
}

void gravity_load(const Vector &x, double t, Vector &f)
{
   f = 0.0;
   f(2) = -density * g;
}

}  // namespace linelast_octet

namespace nlelast_problem
{

double _K;
double _mu;

double K(const Vector &x, double t){return _K;};
double mu(const Vector &x, double t){return _mu;};

}

namespace nlelast_octet
{

double disp_z;

void fixed_bc(const Vector &x, double t, Vector &u)
{
   u = x;
}

void disp_z_bc(const Vector &x, double t, Vector &u)
{
   u = x;
   u(2) -= t * disp_z;
}

}  // namespace nlelast_octet

}  // namespace function_factory

const std::string PrintBoundaryType(const BoundaryType bdr_type)
{
   std::string type;
   switch (bdr_type)
   {
      case BoundaryType::ZERO:
      {
         type = "ZERO";
         break;
      }
      case BoundaryType::DIRICHLET:
      {
         type = "DIRICHLET";
         break;
      }
      case BoundaryType::NEUMANN:
      {
         type = "NEUMANN";
         break;
      }
      default:
      {
         type = "UNDEFINED";
         break;
      }
   }
   return type;
}

ParameterizedProblem::ParameterizedProblem()
   : problem_name(config.GetRequiredOption<std::string>("parameterized_problem/name"))
{ 
   battr.SetSize(1); battr = -1;
   bdr_type.SetSize(1); bdr_type = BoundaryType::NUM_BDR_TYPE;

   scalar_bdr_ptr.SetSize(1);
   vector_bdr_ptr.SetSize(1);

   scalar_bdr_ptr = NULL;
   vector_bdr_ptr = NULL;
};

void ParameterizedProblem::SetParams(const std::string &key, const double &value)
{
   if (!param_map.count(key))
   {
      std::string msg = problem_name + ": unknown parameter name!\n";
      mfem_error(msg.c_str());
   }

   (*param_ptr[param_map[key]]) = value;
}

void ParameterizedProblem::SetParams(const Array<int> &indexes, const Vector &values)
{
   assert(indexes.Size() <= param_num);
   assert(indexes.Size() == values.Size());

   for (int idx = 0; idx < indexes.Size(); idx++)
      (*param_ptr[indexes[idx]]) = values(idx);
}

void ParameterizedProblem::SetSingleRun()
{
   std::string problem_name = GetProblemName();
   std::string param_list_str("single_run/" + problem_name);
   YAML::Node param_list = config.FindNode(param_list_str);
   if (!param_list) mfem_error("Single Run - cannot find the problem name!\n");

   // size_t num_params = param_list.size();
   // for (int p = 0; p < num_params; p++)
   // {
   //    std::string param_name = config.GetRequiredOptionFromDict<std::string>("parameter_name", param_list[p]);
   //    double value = config.GetRequiredOptionFromDict<double>("value", param_list[p]);
   //    SetParams(param_name, value);
   // }

   for(YAML::const_iterator it=param_list.begin(); it != param_list.end(); ++it)
   {
      std::string param_name = it->first.as<std::string>();
      double value = it->second.as<double>();
      SetParams(param_name, value);
   }
}

ParameterizedProblem* InitParameterizedProblem()
{
   ParameterizedProblem *problem = NULL;
   std::string problem_name = config.GetRequiredOption<std::string>("parameterized_problem/name");

   if (problem_name == "poisson0")
   {
      problem = new Poisson0();
   }
   else if (problem_name == "poisson_component")
   {
      problem = new PoissonComponent();
   }
   else if (problem_name == "poisson_spiral")
   {
      problem = new PoissonSpiral();
   }
   else if (problem_name == "channel_flow")
   {
      problem = new ChannelFlow();
   }
   else if (problem_name == "component_flow")
   {
      problem = new ComponentFlow();
   }
   else if (problem_name == "flow_past_array")
   {
      problem = new FlowPastArray();
   }
   else if (problem_name == "backward_facing_step")
   {
      problem = new BackwardFacingStep();
   }
   else if (problem_name == "lid_driven_cavity")
   {
      problem = new LidDrivenCavity();
   }
   else if (problem_name == "force_driven_corner")
   {
      problem = new ForceDrivenCorner();
   }
   else if (problem_name == "periodic_flow_past_array")
   {
      problem = new PeriodicFlowPastArray();
   }
   else if (problem_name == "linelast_disp")
   {
      problem = new LinElastDisp();
   }
   else if (problem_name == "linelast_disp_lcantilever")
   {
      problem = new LinElastDispLCantilever();
   }
   else if (problem_name == "linelast_disp_lattice")
   {
      problem = new LinElastDispLattice();
   }
   else if (problem_name == "linelast_force_cantilever")
   {
      problem = new LinElastForceCantilever();
   }
   else if (problem_name == "linelast_cwtrain")
   {
      problem = new LinElastComponentWiseTrain();
   }
   else if (problem_name == "linelast_cwtrain_bend")
   {
      problem = new LinElastCWTrainBend();
   }
   else if (problem_name == "linelast_cwtrain_benddisp")
   {
      problem = new LinElastCWTrainBendDisp();
   }
   else if (problem_name == "linelast_cwtrain3d")
   {
      problem = new LinElastComponentWiseTrain3D();
   }
   else if (problem_name == "linelast_octet")
   {
      problem = new LinElastOctet();
   }
   else if (problem_name == "linelast_octet_cube")
   {
      problem = new LinElastOctetCube();
   }
   else if (problem_name == "nlelast_octet_cube")
   {
      problem = new NLElastOctetCube();
   }
   else if (problem_name == "linelast_frame_wind")
   {
      problem = new LinElastFrameWind();
   }
   else if (problem_name == "linelast_frame_loadcase")
   {
      problem = new LinElastFrameLoadCase();
   }
   else if (problem_name == "advdiff_flow_past_array")
   {
      problem = new AdvDiffFlowPastArray();
   }
   else
   {
      mfem_error("Unknown parameterized problem name!\n");
   }

   return problem;
}

/*
   Poisson0
*/

Poisson0::Poisson0()
   : PoissonProblem()
{
   param_num = 2;
   battr = -1;
   bdr_type = BoundaryType::ZERO;

   scalar_bdr_ptr.SetSize(1);
   vector_bdr_ptr.SetSize(1);

   // pointer to static function.
   scalar_bdr_ptr = NULL;
   scalar_rhs_ptr = &(function_factory::poisson0::rhs);

   // Default values.
   function_factory::poisson0::k = 1.0;
   function_factory::poisson0::offset = 0.0;

   param_map["k"] = 0;
   param_map["offset"] = 1;

   param_ptr.SetSize(2);
   param_ptr[0] = &(function_factory::poisson0::k);
   param_ptr[1] = &(function_factory::poisson0::offset);
}

/*
   PoissonComponent
*/

PoissonComponent::PoissonComponent()
   : PoissonProblem()
{
   // k (max 3) + offset (1) + bdr_k (max 3) + bdr_offset(1) + bdr_idx(1)
   param_num = 9;
   battr = -1;
   bdr_type = BoundaryType::DIRICHLET;

   // pointer to static function.
   scalar_rhs_ptr = &(function_factory::poisson_component::rhs);
   scalar_bdr_ptr = &(function_factory::poisson_component::bdr);

   // Default values: a constant right-hand side with homogeneous Dirichlet BC.
   function_factory::poisson_component::k = 0.0;
   function_factory::poisson_component::offset = 0.1;
   function_factory::poisson_component::bdr_k = 0.0;
   function_factory::poisson_component::bdr_offset = 0.0;
   function_factory::poisson_component::bdr_idx = -1.0;

   for (int d = 0; d < 3; d++)
   {
      param_map["k" + std::to_string(d)] = d;
      param_map["bdr_k" + std::to_string(d)] = d + 4;
   }
   param_map["offset"] = 3;
   param_map["bdr_offset"] = 7;
   param_map["bdr_idx"] = 8;

   param_ptr.SetSize(param_num);
   for (int d = 0; d < 3; d++)
   {
      param_ptr[d] = &(function_factory::poisson_component::k[d]);
      param_ptr[d + 4] = &(function_factory::poisson_component::bdr_k[d]);
   }
   param_ptr[3] = &(function_factory::poisson_component::offset);
   param_ptr[7] = &(function_factory::poisson_component::bdr_offset);
   param_ptr[8] = &(function_factory::poisson_component::bdr_idx);
}

void PoissonComponent::SetBattr()
{
   double bidx = function_factory::poisson_component::bdr_idx;
   battr.SetSize(1);
   battr = -1;
   if (bidx >= 0.0)
   {
      battr = 1 + floor(bidx);
      assert((battr[0] >= 1) && (battr[0] <= 4));
   }
}

void PoissonComponent::SetParams(const std::string &key, const double &value)
{
   ParameterizedProblem::SetParams(key, value);
   SetBattr();
}

void PoissonComponent::SetParams(const Array<int> &indexes, const Vector &values)
{
   ParameterizedProblem::SetParams(indexes, values);
   SetBattr();
}

/*
   PoissonSpiral
*/

PoissonSpiral::PoissonSpiral()
   : PoissonProblem()
{
   param_num = 4;
   battr = -1;
   bdr_type = BoundaryType::ZERO;

   // pointer to static function.
   scalar_bdr_ptr = NULL;
   scalar_rhs_ptr = &(function_factory::poisson_spiral::rhs);

   // Default values.
   function_factory::poisson_spiral::L = 1.0;
   function_factory::poisson_spiral::Lw = 0.2;
   function_factory::poisson_spiral::k = 1.0;
   function_factory::poisson_spiral::s = 0.6;

   param_map["L"] = 0;
   param_map["Lw"] = 1;
   param_map["k"] = 2;
   param_map["s"] = 3;

   param_ptr.SetSize(param_num);
   param_ptr[0] = &(function_factory::poisson_spiral::L);
   param_ptr[1] = &(function_factory::poisson_spiral::Lw);
   param_ptr[2] = &(function_factory::poisson_spiral::k);
   param_ptr[3] = &(function_factory::poisson_spiral::s);
}

/*
   ChannelFlow
*/

ChannelFlow::ChannelFlow()
   : FlowProblem()
{
   battr.SetSize(5);
   for (int b = 0; b < 5; b++)
      battr[b] = b+1;
   bdr_type.SetSize(5);
   bdr_type = BoundaryType::ZERO;
   bdr_type[1] = BoundaryType::NEUMANN;
   bdr_type[3] = BoundaryType::DIRICHLET;

   // pointer to static function.
   vector_bdr_ptr.SetSize(5);
   vector_rhs_ptr = NULL;
   vector_bdr_ptr = &(function_factory::flow_problem::channel_flow::ubdr);

   param_num = 4;

   // Default values.
   function_factory::flow_problem::nu = 1.0;
   function_factory::flow_problem::channel_flow::L = 1.0;
   function_factory::flow_problem::channel_flow::U = 1.0;
   function_factory::flow_problem::channel_flow::x0 = 0.5;

   param_map["nu"] = 0;
   param_map["L"] = 1;
   param_map["U"] = 2;
   param_map["x0"] = 3;

   param_ptr.SetSize(param_num);
   param_ptr[0] = &(function_factory::flow_problem::nu);
   param_ptr[1] = &(function_factory::flow_problem::channel_flow::L);
   param_ptr[2] = &(function_factory::flow_problem::channel_flow::U);
   param_ptr[3] = &(function_factory::flow_problem::channel_flow::x0);
}

ComponentFlow::ComponentFlow()
   : FlowProblem()
{
   battr.SetSize(5);
   for (int b = 0; b < 5; b++)
      battr[b] = b+1;
   bdr_type.SetSize(5);
   bdr_type = BoundaryType::DIRICHLET;
   bdr_type[4] = BoundaryType::ZERO;

   // pointer to static function.
   vector_bdr_ptr.SetSize(5);
   vector_rhs_ptr = NULL;
   vector_bdr_ptr = &(function_factory::flow_problem::component_flow::ubdr);

   param_num = 1 + 3 * 3 + 3 * 3;
   function_factory::flow_problem::component_flow::u0.SetSize(3);
   function_factory::flow_problem::component_flow::du.SetSize(3);
   function_factory::flow_problem::component_flow::offsets.SetSize(3);
   function_factory::flow_problem::component_flow::k.SetSize(3);

   // Default values.
   function_factory::flow_problem::nu = 1.0;
   function_factory::flow_problem::component_flow::u0 = 0.0;
   function_factory::flow_problem::component_flow::du = 1.0;
   function_factory::flow_problem::component_flow::offsets = 0.0;
   function_factory::flow_problem::component_flow::k = 1.0;

   std::vector<std::string> xc(3), uc(3);
   xc[0] = "_x";
   xc[1] = "_y";
   xc[2] = "_z";
   uc[0] = "_u";
   uc[1] = "_v";
   uc[2] = "_w";

   param_map["nu"] = 0;
   for (int i = 0; i < 3; i++)
   {
      param_map[std::string("u0") + xc[i]] = i + 1;
      param_map[std::string("du") + xc[i]] = i + 4;
      param_map[std::string("offsets") + xc[i]] = i + 7;
      for (int j = 0; j < 3; j++)
         param_map[std::string("k") + uc[i] + xc[j]] = 10 + 3*i + j;
   }

   param_ptr.SetSize(param_num);
   param_ptr[0] = &(function_factory::flow_problem::nu);
   for (int i = 0; i < 3; i++)
   {
      param_ptr[1+i] = &(function_factory::flow_problem::component_flow::u0[i]);
      param_ptr[4+i] = &(function_factory::flow_problem::component_flow::du[i]);
      param_ptr[7+i] = &(function_factory::flow_problem::component_flow::offsets[i]);
      for (int j = 0; j < 3; j++)
         param_ptr[10 + 3*i + j] = &(function_factory::flow_problem::component_flow::k(j,i));
   }
}

/*
   FlowPastArray
*/

FlowPastArray::FlowPastArray()
   : ComponentFlow(), u0(&function_factory::flow_problem::component_flow::u0)
{}

void FlowPastArray::SetParams(const std::string &key, const double &value)
{
   ParameterizedProblem::SetParams(key, value);
   SetBattr();
}

void FlowPastArray::SetParams(const Array<int> &indexes, const Vector &values)
{
   ParameterizedProblem::SetParams(indexes, values);
   SetBattr();
}

void FlowPastArray::SetBattr()
{
   if ((*u0)[0] > 0.0)
   {
      bdr_type[3] = BoundaryType::DIRICHLET;
      bdr_type[1] = BoundaryType::NEUMANN;
   }
   else
   {
      bdr_type[1] = BoundaryType::DIRICHLET;
      bdr_type[3] = BoundaryType::NEUMANN;
   }

   if ((*u0)[1] > 0.0)
   {
      bdr_type[0] = BoundaryType::DIRICHLET;
      bdr_type[2] = BoundaryType::NEUMANN;
   }
   else
   {
      bdr_type[2] = BoundaryType::DIRICHLET;
      bdr_type[0] = BoundaryType::NEUMANN;
   }
}

/*
   BackwardFacingStep
*/

BackwardFacingStep::BackwardFacingStep()
   : FlowProblem()
{
   /* Assume there are only three boundary attributes: 1, 2, 3 */
   battr.SetSize(3);
   for (int b = 0; b < 3; b++)
      battr[b] = b+1;
   
   /*
      1: dirichlet inflow
      2: dirichlet no-slip wall
      3: neumann outflow
   */
   bdr_type.SetSize(3);
   bdr_type[0] = BoundaryType::DIRICHLET;
   bdr_type[1] = BoundaryType::ZERO;
   bdr_type[2] = BoundaryType::NEUMANN;

   // pointer to static function.
   vector_bdr_ptr.SetSize(3);
   vector_rhs_ptr = NULL;
   /* technically only vector_bdr_ptr[0] will be used. */
   vector_bdr_ptr = &(function_factory::flow_problem::backward_facing_step::ubdr);

   /* pointer to initial condition */
   ic_ptr.SetSize(2);
   ic_ptr[0] = &(function_factory::flow_problem::backward_facing_step::uic);
   ic_ptr[1] = &(function_factory::flow_problem::backward_facing_step::pic);

   param_num = 4 + 2 * 4;

   // Default values.
   function_factory::flow_problem::nu = 1.0;
   function_factory::flow_problem::backward_facing_step::y0 = 0.0;
   function_factory::flow_problem::backward_facing_step::y1 = 1.0;
   function_factory::flow_problem::backward_facing_step::u0 = 1.0;

   function_factory::flow_problem::backward_facing_step::amp.SetSize(2);
   function_factory::flow_problem::backward_facing_step::ky.SetSize(2);
   function_factory::flow_problem::backward_facing_step::freq.SetSize(2);
   function_factory::flow_problem::backward_facing_step::t_offset.SetSize(2);
   function_factory::flow_problem::backward_facing_step::amp = 0.0;
   function_factory::flow_problem::backward_facing_step::ky = 0.0;
   function_factory::flow_problem::backward_facing_step::freq = 0.0;
   function_factory::flow_problem::backward_facing_step::t_offset = 0.0;

   param_map["nu"] = 0;
   param_map["y0"] = 1;
   param_map["y1"] = 2;
   param_map["u0"] = 3;

   param_ptr.SetSize(param_num);
   param_ptr[0] = &(function_factory::flow_problem::nu);
   param_ptr[1] = &(function_factory::flow_problem::backward_facing_step::y0);
   param_ptr[2] = &(function_factory::flow_problem::backward_facing_step::y1);
   param_ptr[3] = &(function_factory::flow_problem::backward_facing_step::u0);

   for (int m = 0; m < 2; m++)
   {
      param_map["amp" + std::to_string(m)] = 4 + m * 4;
      param_map["ky" + std::to_string(m)] = 5 + m * 4;
      param_map["freq" + std::to_string(m)] = 6 + m * 4;
      param_map["t_offset" + std::to_string(m)] = 7 + m * 4;
      param_ptr[4 + m * 4] = &(function_factory::flow_problem::backward_facing_step::amp[m]);
      param_ptr[5 + m * 4] = &(function_factory::flow_problem::backward_facing_step::ky[m]);
      param_ptr[6 + m * 4] = &(function_factory::flow_problem::backward_facing_step::freq[m]);
      param_ptr[7 + m * 4] = &(function_factory::flow_problem::backward_facing_step::t_offset[m]);
   }
}

/*
   LidDrivenCavity
*/

LidDrivenCavity::LidDrivenCavity()
   : FlowProblem()
{
   /* Assume there are only five boundary attributes: 1, 2, 3, 4, 5 */
   battr.SetSize(5);
   for (int b = 0; b < 5; b++)
      battr[b] = b+1;
   
   /*
      All boundaries are zero except boundary attribute 3
   */
   bdr_type.SetSize(5);
   bdr_type = BoundaryType::ZERO;
   bdr_type[2] = BoundaryType::DIRICHLET;
   bdr_type[0] = BoundaryType::DIRICHLET;

   // pointer to static function.
   vector_bdr_ptr.SetSize(5);
   vector_rhs_ptr = NULL;
   /* technically only vector_bdr_ptr[2] will be used. */
   vector_bdr_ptr = &(function_factory::flow_problem::lid_driven_cavity::ubdr);

   param_num = 3;

   // Default values.
   function_factory::flow_problem::nu = 1.0;
   function_factory::flow_problem::lid_driven_cavity::u0 = 1.0;
   function_factory::flow_problem::lid_driven_cavity::L = 1.0;

   param_map["nu"] = 0;
   param_map["u0"] = 1;
   param_map["L"] = 2;

   param_ptr.SetSize(param_num);
   param_ptr[0] = &(function_factory::flow_problem::nu);
   param_ptr[1] = &(function_factory::flow_problem::lid_driven_cavity::u0);
   param_ptr[2] = &(function_factory::flow_problem::lid_driven_cavity::L);
}

/*
   PeriodicFlowPastArray
*/

PeriodicFlowPastArray::PeriodicFlowPastArray()
   : FlowProblem()
{
   battr.SetSize(1);
   battr = 5;
   bdr_type.SetSize(1);
   bdr_type = BoundaryType::ZERO;

   // pointer to static function.
   vector_bdr_ptr.SetSize(1);
   vector_bdr_ptr = NULL;
   vector_rhs_ptr = &(function_factory::flow_problem::periodic_flow_past_array::force);

   param_num = 4;
   function_factory::flow_problem::periodic_flow_past_array::f.SetSize(3);

   // Default values.
   function_factory::flow_problem::nu = 1.0;
   function_factory::flow_problem::periodic_flow_past_array::f = 0.0;

   param_map["nu"] = 0;
   param_map["fx"] = 1;
   param_map["fy"] = 2;
   param_map["fz"] = 3;

   param_ptr.SetSize(param_num);
   param_ptr[0] = &(function_factory::flow_problem::nu);
   for (int i = 0; i < 3; i++)
      param_ptr[1+i] = &(function_factory::flow_problem::periodic_flow_past_array::f[i]);

}

/*
   ForceDrivenCorner
*/

ForceDrivenCorner::ForceDrivenCorner()
   : PeriodicFlowPastArray()
{
   battr.SetSize(5);
   for (int b = 0; b < 5; b++)
      battr[b] = b+1;
   bdr_type.SetSize(5);
   bdr_type = BoundaryType::ZERO;
   bdr_type[2] = BoundaryType::NEUMANN;
   bdr_type[3] = BoundaryType::NEUMANN;

   // pointer to static function.
   vector_bdr_ptr.SetSize(5);
   vector_bdr_ptr = NULL;
}

/*
   LinElastDisp
*/

LinElastDisp::LinElastDisp()
    : LinElastProblem()
{
   // pointer to static function.
   bdr_type.SetSize(3);
   battr.SetSize(3);
   vector_bdr_ptr.SetSize(3);
   for (size_t i = 0; i < vector_bdr_ptr.Size(); i++)
   {
      bdr_type[i] = BoundaryType::DIRICHLET;
      battr[i] = i+1;
      vector_bdr_ptr[i] = &(function_factory::linelast_disp::init_disp);
   }

   battr[2] = 3;
   bdr_type[2] = BoundaryType::ZERO;
   vector_bdr_ptr[2] = NULL;
   
   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;

   // Set IC
   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = function_factory::linelast_disp::init_disp;
   
   // Default values.
   function_factory::linelast_disp::rdisp_f = 1.0;
   function_factory::linelast_problem::_lambda = 1.0;
   function_factory::linelast_problem::_mu = 1.0;

   param_map["rdisp_f"] = 0;
   param_map["lambda"] = 1;
   param_map["mu"] = 2;

   param_ptr.SetSize(3);
   param_ptr[0] = &(function_factory::linelast_disp::rdisp_f);
   param_ptr[1] = &(function_factory::linelast_problem::_lambda);
   param_ptr[2] = &(function_factory::linelast_problem::_mu);
}

LinElastDispLCantilever::LinElastDispLCantilever()
    : LinElastProblem()
{
   // pointer to static function.
   bdr_type.SetSize(3);
   battr.SetSize(3);
   vector_bdr_ptr.SetSize(3);
   for (size_t i = 0; i < 2; i++)
   {
      battr[i] = i+1;
      bdr_type[i] = BoundaryType::DIRICHLET;
      vector_bdr_ptr[i] = &(function_factory::linelast_disp::init_disp_lcantilever);
   }

   /* homogeneous Neumann bc */
   battr[2] = 3;
   bdr_type[2] = BoundaryType::NEUMANN;
   vector_bdr_ptr[2] = NULL;
   
   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;
   
   // Default values.
   function_factory::linelast_disp::rdisp_f = 1.0;
   function_factory::linelast_problem::_lambda = 1.0;
   function_factory::linelast_problem::_mu = 1.0;

   param_map["rdisp_f"] = 0;
   param_map["lambda"] = 1;
   param_map["mu"] = 2;

   param_ptr.SetSize(3);
   param_ptr[0] = &(function_factory::linelast_disp::rdisp_f);
   param_ptr[1] = &(function_factory::linelast_problem::_lambda);
   param_ptr[2] = &(function_factory::linelast_problem::_mu);

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = NULL;
}

LinElastDispLattice::LinElastDispLattice()
    : LinElastProblem()
{
   // pointer to static function.
   bdr_type.SetSize(5);
   battr.SetSize(5);
   vector_bdr_ptr.SetSize(5);

   // Down
   battr[0] = 1;
   bdr_type[0] = BoundaryType::NEUMANN;
   vector_bdr_ptr[0] = NULL;

   // Right
   battr[1] = 2;
   bdr_type[1] = BoundaryType::DIRICHLET;
   vector_bdr_ptr[1] = &(function_factory::linelast_disp::init_disp);

   // Up
   battr[2] = 3;
   bdr_type[2] = BoundaryType::NEUMANN;
   vector_bdr_ptr[2] = NULL;

   // Left
   battr[3] = 4;
   bdr_type[3] = BoundaryType::DIRICHLET;
   vector_bdr_ptr[3] = &(function_factory::linelast_disp::init_disp);

   // None
   battr[4] = 5;
   bdr_type[4] = BoundaryType::NEUMANN;
   vector_bdr_ptr[4] = NULL;

   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;

   // Default values.
   function_factory::linelast_disp::rdisp_f = 1.0;
   function_factory::linelast_problem::_lambda = 1.0;
   function_factory::linelast_problem::_mu = 1.0;

   param_map["rdisp_f"] = 0;
   param_map["lambda"] = 1;
   param_map["mu"] = 2;

   param_ptr.SetSize(3);
   param_ptr[0] = &(function_factory::linelast_disp::rdisp_f);
   param_ptr[1] = &(function_factory::linelast_problem::_lambda);
   param_ptr[2] = &(function_factory::linelast_problem::_mu);

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = NULL;

}

LinElastForceCantilever::LinElastForceCantilever()
    : LinElastProblem()
{
   // pointer to static function.
   bdr_type.SetSize(5);
   battr.SetSize(5);
   vector_bdr_ptr.SetSize(5);

   // Down
   battr[0] = 1;
   bdr_type[0] = BoundaryType::NEUMANN;
   vector_bdr_ptr[0] = NULL;

   // Right
   battr[1] = 2;
   bdr_type[1] = BoundaryType::NEUMANN;
   vector_bdr_ptr[1] = &(function_factory::linelast_force::tip_force);

   // Up
   battr[2] = 3;
   bdr_type[2] = BoundaryType::NEUMANN;
   vector_bdr_ptr[2] = NULL;

   // Left
   battr[3] = 4;
   bdr_type[3] = BoundaryType::DIRICHLET;
   vector_bdr_ptr[3] = &(function_factory::linelast_disp::init_disp);

   // None
   battr[4] = 5;
   bdr_type[4] = BoundaryType::NEUMANN;
   vector_bdr_ptr[4] = NULL;
   
   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;
   
   // Default values.
   function_factory::linelast_force::rforce_f = 1.0;
   function_factory::linelast_problem::_lambda = 1.0;
   function_factory::linelast_problem::_mu = 1.0;

   param_map["rforce_f"] = 0;
   param_map["lambda"] = 1;
   param_map["mu"] = 2;

   param_ptr.SetSize(3);
   param_ptr[0] = &(function_factory::linelast_force::rforce_f);
   param_ptr[1] = &(function_factory::linelast_problem::_lambda);
   param_ptr[2] = &(function_factory::linelast_problem::_mu);

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = NULL;
}

LinElastFrameWind::LinElastFrameWind()
    : LinElastProblem()
{
   // pointer to static function.
   bdr_type.SetSize(5);
   battr.SetSize(5);
   vector_bdr_ptr.SetSize(5);

   // battr 1: Wind load
   battr[0] = 1;
   bdr_type[0] = BoundaryType::NEUMANN;
   vector_bdr_ptr[0] = &(function_factory::linelast_frame_wind::wind_load);

   // battr 2: Line load (to be implemented)
   battr[1] = 2;
   bdr_type[1] = BoundaryType::NEUMANN;
   vector_bdr_ptr[1] = NULL;

   // battr 3: Other load (To be implemented)
   battr[2] = 3;
   bdr_type[2] = BoundaryType::NEUMANN;
   vector_bdr_ptr[2] = NULL;

   // battr 4: Dirichlet BCs
   battr[3] = 4;
   bdr_type[3] = BoundaryType::DIRICHLET;
   vector_bdr_ptr[3] = &(function_factory::linelast_frame_wind::dirichlet);

   // battr 5: Unloaded
   battr[4] = 3;
   bdr_type[4] = BoundaryType::NEUMANN;
   vector_bdr_ptr[4] = NULL;

   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;

   // Default values.
   function_factory::linelast_problem::_lambda = 3846153846.0;
   function_factory::linelast_problem::_mu = 769230769.0;
   function_factory::linelast_frame_wind::qwind_f = 500.0; // [N]
   function_factory::linelast_frame_wind::density = 78.5; //[kg/m2]
   function_factory::linelast_frame_wind::g = 9.81; 

   param_map["lambda"] = 0;
   param_map["mu"] = 1;
   param_map["qwind_f"] = 2;
   param_map["density"] = 3;
   param_map["g"] = 4;

   param_ptr.SetSize(5);
   param_ptr[0] = &(function_factory::linelast_problem::_lambda);
   param_ptr[1] = &(function_factory::linelast_problem::_mu);
   param_ptr[2] = &(function_factory::linelast_frame_wind::qwind_f);
   param_ptr[3] = &(function_factory::linelast_frame_wind::density);
   param_ptr[4] = &(function_factory::linelast_frame_wind::g);

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = NULL; // for now, change if current params doesn't work well enough.

   vector_rhs_ptr = &(function_factory::linelast_frame_wind::gravity_load);
}

LinElastFrameLoadCase::LinElastFrameLoadCase()
    : LinElastProblem()
{
   namespace lc = function_factory::linelast_frame_loadcase;
   lc::LoadFrameGeometry();

   // battr 1-7, see OptTower in linelast_cwtrain.py.
   const BoundaryType N = BoundaryType::NEUMANN;
   const std::vector<std::pair<BoundaryType, function_factory::GeneralVectorFunction *>> bcs = {
      {N, &lc::west_load},                           // 1: west facade
      {N, &lc::east_load},                           // 2: east facade
      {N, &lc::roof_load},                           // 3: roof
      {BoundaryType::ZERO, NULL},                    // 4: clamped base
      {N, NULL},                                     // 5: unloaded
      {N, &lc::soffit_load},                         // 6: overhang soffit
      {N, &lc::floor_load}};                         // 7: floor top
   bdr_type.SetSize(bcs.size());
   battr.SetSize(bcs.size());
   vector_bdr_ptr.SetSize(bcs.size());
   for (int b = 0; b < bcs.size(); b++)
   {
      battr[b] = b + 1;
      bdr_type[b] = bcs[b].first;
      vector_bdr_ptr[b] = bcs[b].second;
   }

   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;

   // Default values: the linelast_frame_wind material and self-weight, every other load off.
   function_factory::linelast_problem::_lambda = 3846153846.0;
   function_factory::linelast_problem::_mu = 769230769.0;
   lc::density = 78.5;
   lc::g = 9.81;
   lc::trib = 1.0;
   lc::q_dead = lc::q_roof_dead = lc::q_imposed = 0.0;
   lc::floor_pattern = lc::pattern_bay = lc::pattern_level = 0.0;
   lc::q_wind = lc::wind_model = lc::wind_dir = lc::cpi = 0.0;
   lc::s_k = lc::snow_case = lc::snow_step = 0.0;
   lc::lat_coeff = lc::lat_weight = 0.0;
   lc::lat_k = 1.0;

   const std::vector<std::pair<std::string, double *>> params = {
      {"lambda", &function_factory::linelast_problem::_lambda},
      {"mu", &function_factory::linelast_problem::_mu},
      {"density", &lc::density}, {"g", &lc::g}, {"trib", &lc::trib},
      {"q_dead", &lc::q_dead}, {"q_roof_dead", &lc::q_roof_dead},
      {"q_imposed", &lc::q_imposed}, {"floor_pattern", &lc::floor_pattern},
      {"pattern_bay", &lc::pattern_bay}, {"pattern_level", &lc::pattern_level},
      {"q_wind", &lc::q_wind}, {"wind_model", &lc::wind_model},
      {"wind_dir", &lc::wind_dir}, {"cpi", &lc::cpi},
      {"s_k", &lc::s_k}, {"snow_case", &lc::snow_case}, {"snow_step", &lc::snow_step},
      {"lat_coeff", &lc::lat_coeff}, {"lat_weight", &lc::lat_weight}, {"lat_k", &lc::lat_k}};
   param_ptr.SetSize(params.size());
   for (int p = 0; p < params.size(); p++)
   {
      param_map[params[p].first] = p;
      param_ptr[p] = params[p].second;
   }

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = NULL;

   vector_rhs_ptr = &(lc::self_weight);
}

LinElastOctet::LinElastOctet()
    : LinElastProblem()
{
   // All other boundaries are traction-free.
   bdr_type.SetSize(3);
   battr.SetSize(3);
   vector_bdr_ptr.SetSize(3);

   // battr 1: Clamped
   battr[0] = 1;
   bdr_type[0] = BoundaryType::ZERO;
   vector_bdr_ptr[0] = NULL;

   // battr 3: Vertical traction
   battr[1] = 3;
   bdr_type[1] = BoundaryType::NEUMANN;
   vector_bdr_ptr[1] = &(function_factory::linelast_octet::force_z_bc);

   // battr 4: Clamped
   battr[2] = 4;
   bdr_type[2] = BoundaryType::ZERO;
   vector_bdr_ptr[2] = NULL;

   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;

   // Default values.
   function_factory::linelast_problem::_lambda = 5.711538461538462;
   function_factory::linelast_problem::_mu = 3.8076923076923075;
   function_factory::linelast_octet::force_z = 0.0;
   function_factory::linelast_octet::density = 0.0;
   function_factory::linelast_octet::g = 0.0;

   param_map["lambda"] = 0;
   param_map["mu"] = 1;
   param_map["force_z"] = 2;
   param_map["density"] = 3;
   param_map["g"] = 4;

   param_ptr.SetSize(5);
   param_ptr[0] = &(function_factory::linelast_problem::_lambda);
   param_ptr[1] = &(function_factory::linelast_problem::_mu);
   param_ptr[2] = &(function_factory::linelast_octet::force_z);
   param_ptr[3] = &(function_factory::linelast_octet::density);
   param_ptr[4] = &(function_factory::linelast_octet::g);

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = NULL;

   vector_rhs_ptr = &(function_factory::linelast_octet::gravity_load);
}

LinElastOctetCube::LinElastOctetCube()
    : LinElastOctet()
{
   // battr 2: Prescribed vertical displacement
   battr.Append(2);
   bdr_type.Append(BoundaryType::DIRICHLET);
   vector_bdr_ptr.Append(&(function_factory::linelast_octet::disp_z_bc));

   function_factory::linelast_octet::disp_z = 0.0;
   param_map["disp_z"] = param_ptr.Size();
   param_ptr.Append(&(function_factory::linelast_octet::disp_z));
}

NLElastOctetCube::NLElastOctetCube()
    : ParameterizedProblem()
{
   // All other boundaries are traction-free.
   bdr_type.SetSize(2);
   battr.SetSize(2);
   vector_bdr_ptr.SetSize(2);

   // battr 1: Clamped
   battr[0] = 1;
   bdr_type[0] = BoundaryType::DIRICHLET;
   vector_bdr_ptr[0] = &(function_factory::nlelast_octet::fixed_bc);

   // battr 2: Prescribed vertical displacement
   battr[1] = 2;
   bdr_type[1] = BoundaryType::DIRICHLET;
   vector_bdr_ptr[1] = &(function_factory::nlelast_octet::disp_z_bc);

   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::nlelast_problem::K;
   general_scalar_ptr[1] = function_factory::nlelast_problem::mu;

   // Default values.
   function_factory::nlelast_problem::_K = 10.0;
   function_factory::nlelast_problem::_mu = 1.0;
   function_factory::nlelast_octet::disp_z = 0.28;

   param_map["K"] = 0;
   param_map["mu"] = 1;
   param_map["disp_z"] = 2;

   param_ptr.SetSize(3);
   param_ptr[0] = &(function_factory::nlelast_problem::_K);
   param_ptr[1] = &(function_factory::nlelast_problem::_mu);
   param_ptr[2] = &(function_factory::nlelast_octet::disp_z);

   // Initial condition is the undeformed configuration.
   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = &(function_factory::nlelast_octet::fixed_bc);
}

/*
   AdvDiffFlowPastArray
*/

AdvDiffFlowPastArray::AdvDiffFlowPastArray()
   : FlowPastArray(), flow_problem(new FlowPastArray)
{
   function_factory::advdiff_problem::analytic_flow = false;
   function_factory::advdiff_problem::flow_problem = flow_problem;

   bdr_type.SetSize(5);
   bdr_type = BoundaryType::DIRICHLET;
   bdr_type[4] = BoundaryType::NEUMANN;

   scalar_rhs_ptr = NULL;
   scalar_bdr_ptr.SetSize(5);
   scalar_bdr_ptr = &(function_factory::advdiff_problem::advdiff_flow_past_array::qbdr);

   // q0 + dq + qoffset + qk(3)
   param_num += 1 + 1 + 1 + 3;
   const int p0 = flow_problem->GetNumParams();

   param_map["q0"] = p0;
   param_map["dq"] = p0 + 1;
   param_map["qoffset"] = p0 + 2;
   param_map["qk_x"] = p0 + 3;
   param_map["qk_y"] = p0 + 4;
   param_map["qk_z"] = p0 + 5;

   // default values.
   function_factory::advdiff_problem::advdiff_flow_past_array::q0 = 1.0;
   function_factory::advdiff_problem::advdiff_flow_past_array::dq = 0.1;
   function_factory::advdiff_problem::advdiff_flow_past_array::qoffset = 0.0;
   function_factory::advdiff_problem::advdiff_flow_past_array::qk.SetSize(3);
   function_factory::advdiff_problem::advdiff_flow_past_array::qk = 0.0;

   param_ptr.Append(&(function_factory::advdiff_problem::advdiff_flow_past_array::q0));
   param_ptr.Append(&(function_factory::advdiff_problem::advdiff_flow_past_array::dq));
   param_ptr.Append(&(function_factory::advdiff_problem::advdiff_flow_past_array::qoffset));
   for (int j = 0; j < 3; j++)
      param_ptr.Append(&(function_factory::advdiff_problem::advdiff_flow_past_array::qk(j)));
}

AdvDiffFlowPastArray::~AdvDiffFlowPastArray()
{
   delete flow_problem;
}

LinElastComponentWiseTrain::LinElastComponentWiseTrain()
    : LinElastProblem()
{
   // pointer to static function.
   bdr_type.SetSize(5);
   battr.SetSize(5);
   vector_bdr_ptr.SetSize(5);

   // Down
   battr[0] = 1;
   bdr_type[0] = BoundaryType::NEUMANN;
   vector_bdr_ptr[0] = &(function_factory::linelast_cwtrain::down_disp);

   // Right
   battr[1] = 2;
   bdr_type[1] = BoundaryType::NEUMANN;
   vector_bdr_ptr[1] = &(function_factory::linelast_cwtrain::right_disp);

   // Up
   battr[2] = 3;
   bdr_type[2] = BoundaryType::NEUMANN;
   vector_bdr_ptr[2] = &(function_factory::linelast_cwtrain::up_disp);

   // Left
   battr[3] = 4;
   bdr_type[3] = BoundaryType::DIRICHLET;
   vector_bdr_ptr[3] = &(function_factory::linelast_cwtrain::left_disp);

   // None
   battr[4] = 5;
   bdr_type[4] = BoundaryType::NEUMANN;
   vector_bdr_ptr[4] = NULL;

   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;

   // Probabilities default values
   function_factory::linelast_cwtrain::lx = 0.0;
   function_factory::linelast_cwtrain::ly = 0.0;
   function_factory::linelast_cwtrain::rx = 0.0;
   function_factory::linelast_cwtrain::ry = 0.0;
   function_factory::linelast_cwtrain::dx = 0.0;
   function_factory::linelast_cwtrain::dy = 0.0;
   function_factory::linelast_cwtrain::ux = 0.0;
   function_factory::linelast_cwtrain::uy = 0.0;
   function_factory::linelast_cwtrain::bx = 0.0;
   function_factory::linelast_cwtrain::by = 0.0;

   // Constant force default values
   function_factory::linelast_cwtrain::l_ux= 0.0;
   function_factory::linelast_cwtrain::l_uy = 0.0;
   function_factory::linelast_cwtrain::r_fx = 0.0;
   function_factory::linelast_cwtrain::r_fy = 0.0;
   function_factory::linelast_cwtrain::u_fx = 0.0;
   function_factory::linelast_cwtrain::u_fy = 0.0;
   function_factory::linelast_cwtrain::d_fx = 0.0;
   function_factory::linelast_cwtrain::d_fy = 0.0;
   function_factory::linelast_cwtrain::b_fx = 0.0;
   function_factory::linelast_cwtrain::b_fy = 0.0;

   // Amplitudes default values
   function_factory::linelast_cwtrain::xu_amp = 1.0;
   function_factory::linelast_cwtrain::yu_amp = 1.0;
   function_factory::linelast_cwtrain::xf_amp = 1.0;
   function_factory::linelast_cwtrain::yf_amp = 1.0;
   function_factory::linelast_cwtrain::bxf_amp = 1.0;
   function_factory::linelast_cwtrain::byf_amp = 1.0;

   // Frequencies default values
   function_factory::linelast_cwtrain::xu_freq = 1.0;
   function_factory::linelast_cwtrain::yu_freq = 1.0;
   function_factory::linelast_cwtrain::xf_freq = 1.0;
   function_factory::linelast_cwtrain::yf_freq = 1.0;
   function_factory::linelast_cwtrain::bxf_freq = 1.0;
   function_factory::linelast_cwtrain::byf_freq = 1.0;

   // Sine offsets default values
   function_factory::linelast_cwtrain::yu_offset = 0.0;
   function_factory::linelast_cwtrain::xu_offset = 0.0;
   function_factory::linelast_cwtrain::xf_offset = 0.0;
   function_factory::linelast_cwtrain::yf_offset = 0.0;
   function_factory::linelast_cwtrain::bxf_offset = 0.0;
   function_factory::linelast_cwtrain::byf_offset = 0.0;
   
   // Material parameters default values
   function_factory::linelast_problem::_lambda = 1.0;
   function_factory::linelast_problem::_mu = 1.0;

   // Parameter map
   param_map["l_ux"] = 0;
   param_map["l_uy"] = 1;
   param_map["r_fx"] = 2;
   param_map["r_fy"] = 3;
   param_map["u_fx"] = 4;
   param_map["u_fy"] = 5;
   param_map["d_fx"] = 6;
   param_map["d_fy"] = 7;
   param_map["lx"] = 8;
   param_map["ly"] = 9;
   param_map["rx"] = 10;
   param_map["ry"] = 11;
   param_map["dx"] = 12;
   param_map["dy"] = 13;
   param_map["ux"] = 14;
   param_map["uy"] = 15;
   param_map["lambda"] = 16;
   param_map["mu"] = 17;
   param_map["xu_amp"] = 18;
   param_map["xu_freq"] = 19;
   param_map["xu_offset"] = 20;
   param_map["xf_amp"] = 21;
   param_map["xf_freq"] = 22;
   param_map["xf_offset"] = 23;
   param_map["yu_amp"] = 24;
   param_map["yu_freq"] = 25;
   param_map["yu_offset"] = 26;
   param_map["yf_amp"] = 27;
   param_map["yf_freq"] = 28;
   param_map["yf_offset"] = 29;
   param_map["b_fx"] = 30;
   param_map["b_fy"] = 31;
   param_map["bxf_amp"] = 32;
   param_map["bxf_freq"] = 33;
   param_map["bxf_offset"] = 34;
   param_map["byf_amp"] = 35;
   param_map["byf_freq"] = 36;
   param_map["byf_offset"] = 37;
   param_map["bx"] = 38;
   param_map["by"] = 39;

   param_ptr.SetSize(40);
   param_ptr[0] = &(function_factory::linelast_cwtrain::l_ux);
   param_ptr[1] = &(function_factory::linelast_cwtrain::l_uy);
   param_ptr[2] = &(function_factory::linelast_cwtrain::r_fx);
   param_ptr[3] = &(function_factory::linelast_cwtrain::r_fy);
   param_ptr[4] = &(function_factory::linelast_cwtrain::u_fx);
   param_ptr[5] = &(function_factory::linelast_cwtrain::u_fy);
   param_ptr[6] = &(function_factory::linelast_cwtrain::d_fx);
   param_ptr[7] = &(function_factory::linelast_cwtrain::d_fy);
   param_ptr[8] = &(function_factory::linelast_cwtrain::lx);
   param_ptr[9] = &(function_factory::linelast_cwtrain::ly);
   param_ptr[10] = &(function_factory::linelast_cwtrain::rx);
   param_ptr[11] = &(function_factory::linelast_cwtrain::ry);
   param_ptr[12] = &(function_factory::linelast_cwtrain::dx);
   param_ptr[13] = &(function_factory::linelast_cwtrain::dy);
   param_ptr[14] = &(function_factory::linelast_cwtrain::ux);
   param_ptr[15] = &(function_factory::linelast_cwtrain::uy);
   param_ptr[16] = &(function_factory::linelast_problem::_lambda);
   param_ptr[17] = &(function_factory::linelast_problem::_mu);
   param_ptr[18] = &(function_factory::linelast_cwtrain::xu_amp);
   param_ptr[19] = &(function_factory::linelast_cwtrain::xu_freq);
   param_ptr[20] = &(function_factory::linelast_cwtrain::xu_offset);
   param_ptr[21] = &(function_factory::linelast_cwtrain::xf_amp);
   param_ptr[22] = &(function_factory::linelast_cwtrain::xf_freq);
   param_ptr[23] = &(function_factory::linelast_cwtrain::xf_offset);
   param_ptr[24] = &(function_factory::linelast_cwtrain::yu_amp);
   param_ptr[25] = &(function_factory::linelast_cwtrain::yu_freq);
   param_ptr[26] = &(function_factory::linelast_cwtrain::yu_offset);
   param_ptr[27] = &(function_factory::linelast_cwtrain::yf_amp);
   param_ptr[28] = &(function_factory::linelast_cwtrain::yf_freq);
   param_ptr[29] = &(function_factory::linelast_cwtrain::yf_offset);

   param_ptr[30] = &(function_factory::linelast_cwtrain::b_fx);
   param_ptr[31] = &(function_factory::linelast_cwtrain::b_fy);
   param_ptr[32] = &(function_factory::linelast_cwtrain::bxf_amp);
   param_ptr[33] = &(function_factory::linelast_cwtrain::bxf_freq);
   param_ptr[34] = &(function_factory::linelast_cwtrain::bxf_offset);
   param_ptr[35] = &(function_factory::linelast_cwtrain::byf_amp);
   param_ptr[36] = &(function_factory::linelast_cwtrain::byf_freq);
   param_ptr[37] = &(function_factory::linelast_cwtrain::byf_offset);
   param_ptr[38] = &(function_factory::linelast_cwtrain::bx);
   param_ptr[39] = &(function_factory::linelast_cwtrain::by);

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = &(function_factory::linelast_cwtrain::body_force); 
}

LinElastCWTrainBend::LinElastCWTrainBend()
    : LinElastProblem()
{
   // All other boundaries are traction-free.
   bdr_type.SetSize(2);
   battr.SetSize(2);
   vector_bdr_ptr.SetSize(2);

   // Right: beam end-load {N, V, M}
   battr[0] = 2;
   bdr_type[0] = BoundaryType::NEUMANN;
   vector_bdr_ptr[0] = &(function_factory::linelast_cwtrain_bend::end_load);

   // Left: clamped
   battr[1] = 4;
   bdr_type[1] = BoundaryType::ZERO;
   vector_bdr_ptr[1] = NULL;

   // Set materials
   general_scalar_ptr.SetSize(2);
   general_scalar_ptr[0] = function_factory::linelast_problem::lambda;
   general_scalar_ptr[1] = function_factory::linelast_problem::mu;

   // Default values.
   function_factory::linelast_cwtrain_bend::force_n = 0.0;
   function_factory::linelast_cwtrain_bend::force_s = 0.0;
   function_factory::linelast_cwtrain_bend::force_m = 0.0;
   function_factory::linelast_problem::_lambda = 1.0;
   function_factory::linelast_problem::_mu = 1.0;

   param_map["force_n"] = 0;
   param_map["force_s"] = 1;
   param_map["force_m"] = 2;
   param_map["lambda"] = 3;
   param_map["mu"] = 4;

   param_ptr.SetSize(5);
   param_ptr[0] = &(function_factory::linelast_cwtrain_bend::force_n);
   param_ptr[1] = &(function_factory::linelast_cwtrain_bend::force_s);
   param_ptr[2] = &(function_factory::linelast_cwtrain_bend::force_m);
   param_ptr[3] = &(function_factory::linelast_problem::_lambda);
   param_ptr[4] = &(function_factory::linelast_problem::_mu);

   general_vector_ptr.SetSize(1);
   general_vector_ptr[0] = NULL;
}

void LinElastCWTrainBend::SetLoadedFaceGeometry(const Array<Mesh *> &meshes)
{
   // Bounding box of the loaded face (battr 2) over all subdomains.
   Vector lo(2), hi(2);
   lo = infinity();
   hi = -infinity();
   for (int m = 0; m < meshes.Size(); m++)
      for (int be = 0; be < meshes[m]->GetNBE(); be++)
      {
         if (meshes[m]->GetBdrAttribute(be) != 2) continue;

         Array<int> vtx;
         meshes[m]->GetBdrElementVertices(be, vtx);
         for (int v = 0; v < vtx.Size(); v++)
         {
            const double *x = meshes[m]->GetVertex(vtx[v]);
            for (int d = 0; d < 2; d++)
            {
               lo(d) = min(lo(d), x[d]);
               hi(d) = max(hi(d), x[d]);
            }
         }
      }

   // The face is straight, so its normal is along the axis of smaller extent.
   const int n = ((hi(1) - lo(1)) > (hi(0) - lo(0))) ? 0 : 1;
   function_factory::linelast_cwtrain_bend::load_axis = n;
   function_factory::linelast_cwtrain_bend::force_c = 0.5 * (lo(1 - n) + hi(1 - n));
}

LinElastCWTrainBendDisp::LinElastCWTrainBendDisp()
    : LinElastCWTrainBend()
{
   bdr_type[0] = BoundaryType::DIRICHLET;
}

LinElastComponentWiseTrain3D::LinElastComponentWiseTrain3D()
    : LinElastComponentWiseTrain()
{
   namespace cw = function_factory::linelast_cwtrain;

   // Same as 2D, plus the z-faces. The remaining boundary (battr 7) is traction-free.
   bdr_type.SetSize(6);
   battr.SetSize(6);
   vector_bdr_ptr.SetSize(6);

   // In (-z)
   battr[4] = 5;
   bdr_type[4] = BoundaryType::NEUMANN;
   vector_bdr_ptr[4] = &(cw::in_disp);

   // Out (+z)
   battr[5] = 6;
   bdr_type[5] = BoundaryType::NEUMANN;
   vector_bdr_ptr[5] = &(cw::out_disp);

   // z-components and z-faces, appended to the 2D parameters with the same defaults.
   struct { const char *name; double *ptr; double value; } params3d[] = {
      {"lz", &cw::lz, 0.0}, {"rz", &cw::rz, 0.0}, {"dz", &cw::dz, 0.0}, {"uz", &cw::uz, 0.0},
      {"ix", &cw::ix, 0.0}, {"iy", &cw::iy, 0.0}, {"iz", &cw::iz, 0.0},
      {"ox", &cw::ox, 0.0}, {"oy", &cw::oy, 0.0}, {"oz", &cw::oz, 0.0},
      {"l_uz", &cw::l_uz, 0.0}, {"r_fz", &cw::r_fz, 0.0}, {"u_fz", &cw::u_fz, 0.0}, {"d_fz", &cw::d_fz, 0.0},
      {"i_fx", &cw::i_fx, 0.0}, {"i_fy", &cw::i_fy, 0.0}, {"i_fz", &cw::i_fz, 0.0},
      {"o_fx", &cw::o_fx, 0.0}, {"o_fy", &cw::o_fy, 0.0}, {"o_fz", &cw::o_fz, 0.0},
      {"zu_amp", &cw::zu_amp, 1.0}, {"zu_freq", &cw::zu_freq, 1.0}, {"zu_offset", &cw::zu_offset, 0.0},
      {"zf_amp", &cw::zf_amp, 1.0}, {"zf_freq", &cw::zf_freq, 1.0}, {"zf_offset", &cw::zf_offset, 0.0},
   };
   for (const auto &p : params3d)
   {
      *p.ptr = p.value;
      param_map[p.name] = param_ptr.Size();
      param_ptr.Append(p.ptr);
   }
}