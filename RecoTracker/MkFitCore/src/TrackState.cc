#include "RecoTracker/MkFitCore/interface/cms_common_macros.h"
#include "RecoTracker/MkFitCore/interface/TrackState.h"
#include "Matrix.h"

namespace mkfit {

  //==============================================================================
  // TrackErrCCS
  //==============================================================================

  TrackErrCCS::TrackErrCCS(const TrackState& s, const SVector3& n)
      : m_x(s.x()), m_y(s.y()), m_invpt(s.invpT()), m_theta(s.theta()) {
    const float phi = s.momPhi(), theta = s.theta();
    const float sinP = std::sin(phi), cosP = std::cos(phi), sinT = std::sin(theta), cosT = std::cos(theta);
    // The curvilinear frame: t along the momentum, U the x_perp and V the y_perp direction.
    const float t[3] = {sinT * cosP, sinT * sinP, cosT};
    const float U[3] = {-sinP, cosP, 0.f};
    const float V[3] = {-cosT * cosP, -cosT * sinP, sinT};
    const float nU = n.At(0) * U[0] + n.At(1) * U[1];
    const float nV = n.At(0) * V[0] + n.At(1) * V[1] + n.At(2) * V[2];
    float nt = n.At(0) * t[0] + n.At(1) * t[1] + n.At(2) * t[2];
    const float ntmin = 1e-6f * std::sqrt(n.At(0) * n.At(0) + n.At(1) * n.At(1) + n.At(2) * n.At(2));
    if (std::abs(nt) < ntmin)
      nt = std::copysign(ntmin, nt);
    // ds = dsU x_perp + dsV y_perp.
    const float dsU = -nU / nt, dsV = -nV / nt;
    // phi turns by dphi/ds = inv_k / p, inv_k = -q 0.01 sol Bz (as in MiniPropagators), 1/p = sin(theta) / pT.
    const float bz = Config::bFieldFromZR(s.z(), std::hypot(s.x(), s.y()));
    const float q = s.charge < 0 ? -1.f : 1.f;
    const float kappa = -q * 0.01f * Const::sol * bz * s.invpT() * sinT;

    // The Jacobian from curvilinear (q/p, lambda, phi, x_perp, y_perp) to CCS on the plane. With ds = 0 its rows
    // are those of jacobianCurvToCCS() in PropagationMPlexCommon.cc.
    ROOT::Math::SMatrix<float, 6, 5> J;
    for (int k = 0; k < 3; ++k) {
      J(k, 3) = U[k] + t[k] * dsU;
      J(k, 4) = V[k] + t[k] * dsV;
    }
    J(3, 0) = q / sinT;
    J(3, 1) = s.invpT() * cosT / sinT;
    J(4, 2) = 1.f;
    J(4, 3) = kappa * dsU;
    J(4, 4) = kappa * dsV;
    J(5, 1) = -1.f;
    for (int i = 0; i < 6; ++i)
      for (int k = 0; k < 5; ++k)
        m_jac[i][k] = J(i, k);
    m_curv = s.errors;
    m_cov = ROOT::Math::Similarity(J, s.errors);

    const SMatrixSym55& e = s.errors;
    m_var_ds = dsU * dsU * e.At(3, 3) + 2.f * dsU * dsV * e.At(3, 4) + dsV * dsV * e.At(4, 4);
  }

  float TrackErrCCS::sigmaOfRows(const float a[5]) const {
    float v = 0.f;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j)
        v += a[i] * m_curv.At(i, j) * a[j];
    return std::sqrt(v);
  }

  float TrackErrCCS::eposR() const {
    const float r = std::hypot(m_x, m_y);
    float a[5];
    for (int k = 0; k < 5; ++k)
      a[k] = (m_x * m_jac[0][k] + m_y * m_jac[1][k]) / r;
    return sigmaOfRows(a);
  }

  float TrackErrCCS::eposPhi() const {
    const float r2 = m_x * m_x + m_y * m_y;
    float a[5];
    for (int k = 0; k < 5; ++k)
      a[k] = (-m_y * m_jac[0][k] + m_x * m_jac[1][k]) / r2;
    return sigmaOfRows(a);
  }

  //==============================================================================
  // TrackState
  //==============================================================================

  void TrackState::setErrorsFromCCS(const SMatrixSym66& ccs) {
    const float invpt = parameters.At(3);
    const float phi = parameters.At(4);
    const float theta = parameters.At(5);
    const SMatrix66 jac =
        jacobianCCSToCurvilinear(invpt, std::cos(phi), std::sin(phi), std::cos(theta), std::sin(theta), charge);
    // The last row and column of jac are zero.
    const SMatrixSym66 c = ROOT::Math::Similarity(jac, ccs);
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j)
        errors.At(i, j) = c.At(i, j);
  }

  void TrackState::convertFromCartesianToCCS() {
    //assume we are currently in cartesian coordinates and want to move to ccs
    const float px = parameters.At(3);
    const float py = parameters.At(4);
    const float pz = parameters.At(5);
    const float pt = std::sqrt(px * px + py * py);
    const float phi = getPhi(px, py);
    const float theta = getTheta(pt, pz);
    parameters.At(3) = 1.f / pt;
    parameters.At(4) = phi;
    parameters.At(5) = theta;
  }

  SMatrix66 TrackState::jacobianCartesianToCCS(float px, float py, float pz) const {
    //arguments are passed so that the function can be used both starting from ccs and from cartesian
    SMatrix66 jac = ROOT::Math::SMatrixIdentity();
    const float pt = std::sqrt(px * px + py * py);
    const float p2 = px * px + py * py + pz * pz;
    jac(3, 3) = -px / (pt * pt * pt);
    jac(3, 4) = -py / (pt * pt * pt);
    jac(4, 3) = -py / (pt * pt);
    jac(4, 4) = px / (pt * pt);
    jac(5, 3) = px * pz / (pt * p2);
    jac(5, 4) = py * pz / (pt * p2);
    jac(5, 5) = -pt / p2;
    return jac;
  }

  void TrackState::convertFromGlbCurvilinearToCCS() {
    // The same as convertFromCartesianToCCS(): the errors are curvilinear in either representation.
    const float px = parameters.At(3);
    const float py = parameters.At(4);
    const float pz = parameters.At(5);
    const float pt = std::sqrt(px * px + py * py);
    const float phi = getPhi(px, py);
    const float theta = getTheta(pt, pz);
    parameters.At(3) = 1.f / pt;
    parameters.At(4) = phi;
    parameters.At(5) = theta;
  }

  void TrackState::convertFromCCSToGlbCurvilinear() {
    // Parameters only, CCS to Cartesian momentum: the errors are curvilinear in either representation.
    const float invpt = parameters.At(3);
    const float phi = parameters.At(4);
    const float theta = parameters.At(5);
    const float pt = 1.f / invpt;
    float cosP = std::cos(phi);
    float sinP = std::sin(phi);
    float cosT = std::cos(theta);
    float sinT = std::sin(theta);
    parameters.At(3) = cosP * pt;
    parameters.At(4) = sinP * pt;
    parameters.At(5) = cosT * pt / sinT;
  }

  SMatrix66 TrackState::jacobianCCSToCurvilinear(
      float invpt, float cosP, float sinP, float cosT, float sinT, short charge) const {
    SMatrix66 jac;
    jac(3, 0) = -sinP;
    jac(4, 0) = -cosP * cosT;
    jac(3, 1) = cosP;
    jac(4, 1) = -sinP * cosT;
    jac(4, 2) = sinT;
    jac(0, 3) = charge * sinT;
    jac(0, 5) = charge * cosT * invpt;
    jac(1, 5) = -1.f;
    jac(2, 4) = 1.f;

    return jac;
  }

  bool TrackState::hasNanNSillyValues() const {
    bool is_silly = false;
    for (int i = 0; i < 5; ++i) {
      for (int j = 0; j <= i; ++j) {
        if ((i == j && errors.At(i, j) < 0) || !isFinite(errors.At(i, j))) {
          is_silly = true;
          return is_silly;
        }
      }
    }
    return is_silly;
  }

}  // namespace mkfit
