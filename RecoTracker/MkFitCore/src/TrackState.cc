#include "RecoTracker/MkFitCore/interface/cms_common_macros.h"
#include "RecoTracker/MkFitCore/interface/TrackState.h"
#include "Matrix.h"

namespace mkfit {

  //==============================================================================
  // TrackState
  //==============================================================================

  namespace {
    // Row i of the Jacobian from curvilinear (q/p, lambda, phi, x_perp, y_perp) to CCS (x, y, z, 1/pT, phi, theta)
    // at the CCS parameters: at most two non-zero elements, v[0] and v[1] at curvilinear indices k[0] and k[1].
    // The same elements as jacobianCurvToCCS() in PropagationMPlexCommon.cc.
    struct JacRowCurvToCCS {
      int n = 0;
      int k[2];
      float v[2];
      void add(int kk, float vv) {
        k[n] = kk;
        v[n] = vv;
        ++n;
      }
    };

    JacRowCurvToCCS jacRowCurvToCCS(int i, const SVector6 &par, short charge) {
      JacRowCurvToCCS r;
      const float phi = par.At(4), theta = par.At(5);
      switch (i) {
        case 0:
          r.add(3, -std::sin(phi));
          r.add(4, -std::cos(theta) * std::cos(phi));
          break;
        case 1:
          r.add(3, std::cos(phi));
          r.add(4, -std::cos(theta) * std::sin(phi));
          break;
        case 2:
          r.add(4, std::sin(theta));
          break;
        case 3: {
          const float sinT = std::sin(theta);
          r.add(0, (charge < 0 ? -1.f : 1.f) / sinT);
          r.add(1, par.At(3) * std::cos(theta) / sinT);
          break;
        }
        case 4:
          r.add(2, 1.f);
          break;
        case 5:
          r.add(1, -1.f);
          break;
      }
      return r;
    }
  }  // namespace

  float TrackState::errCCS(int i, int j) const {
    const JacRowCurvToCCS a = jacRowCurvToCCS(i, parameters, charge);
    const JacRowCurvToCCS b = jacRowCurvToCCS(j, parameters, charge);
    float sum = 0.f;
    for (int p = 0; p < a.n; ++p)
      for (int q = 0; q < b.n; ++q)
        sum += a.v[p] * b.v[q] * errors.At(a.k[p], b.k[q]);
    return sum;
  }

  SMatrixSym66 TrackState::errorsCCS() const {
    SMatrixSym66 e;
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j <= i; ++j)
        e.At(i, j) = errCCS(i, j);
    return e;
  }

  void TrackState::convertErrorsFromCCSToCurvilinear() {
    const float invpt = parameters.At(3);
    const float phi = parameters.At(4);
    const float theta = parameters.At(5);
    SMatrix66 jac =
        jacobianCCSToCurvilinear(invpt, std::cos(phi), std::sin(phi), std::cos(theta), std::sin(theta), charge);
    errors = ROOT::Math::Similarity(jac, errors);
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
    SMatrix66 jac = jacobianCartesianToCCS(px, py, pz);
    errors = ROOT::Math::Similarity(jac, errors);
  }

  void TrackState::convertFromCCSToCartesian() {
    //assume we are currently in ccs coordinates and want to move to cartesian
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
    SMatrix66 jac = jacobianCCSToCartesian(invpt, phi, theta);
    errors = ROOT::Math::Similarity(jac, errors);
  }

  SMatrix66 TrackState::jacobianCCSToCartesian(float invpt, float phi, float theta) const {
    //arguments are passed so that the function can be used both starting from ccs and from cartesian
    SMatrix66 jac = ROOT::Math::SMatrixIdentity();
    float cosP = std::cos(phi);
    float sinP = std::sin(phi);
    float cosT = std::cos(theta);
    float sinT = std::sin(theta);
    const float pt = 1.f / invpt;
    jac(3, 3) = -cosP * pt * pt;
    jac(3, 4) = -sinP * pt;
    jac(4, 3) = -sinP * pt * pt;
    jac(4, 4) = cosP * pt;
    jac(5, 3) = -cosT * pt * pt / sinT;
    jac(5, 5) = -pt / (sinT * sinT);
    return jac;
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

  void TrackState::convertFromGlbCurvilinearToCCS(bool convertErrors) {
    //assume we are currently in global state with curvilinear error and want to move to ccs
    const float px = parameters.At(3);
    const float py = parameters.At(4);
    const float pz = parameters.At(5);
    const float pt = std::sqrt(px * px + py * py);
    const float phi = getPhi(px, py);
    const float theta = getTheta(pt, pz);
    parameters.At(3) = 1.f / pt;
    parameters.At(4) = phi;
    parameters.At(5) = theta;
    if (!convertErrors)
      return;
    SMatrix66 jac = jacobianCurvilinearToCCS(px, py, pz, charge);
    errors = ROOT::Math::Similarity(jac, errors);
  }

  void TrackState::convertFromCCSToGlbCurvilinear(bool convertErrors) {
    //assume we are currently in ccs coordinates and want to move to global state with curvilinear error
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
    if (!convertErrors)
      return;
    SMatrix66 jac = jacobianCCSToCurvilinear(invpt, cosP, sinP, cosT, sinT, charge);
    errors = ROOT::Math::Similarity(jac, errors);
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

  SMatrix66 TrackState::jacobianCurvilinearToCCS(float px, float py, float pz, short charge) const {
    const float pt2 = px * px + py * py;
    const float pt = sqrt(pt2);
    const float invpt2 = 1.f / pt2;
    const float invpt = 1.f / pt;
    const float invp = 1.f / sqrt(pt2 + pz * pz);
    const float sinPhi = py * invpt;
    const float cosPhi = px * invpt;
    const float sinLam = pz * invp;
    const float cosLam = pt * invp;

    SMatrix66 jac;
    jac(0, 3) = -sinPhi;
    jac(0, 4) = -sinLam * cosPhi;
    jac(1, 3) = cosPhi;
    jac(1, 4) = -sinLam * sinPhi;
    jac(2, 4) = cosLam;
    jac(3, 0) = charge / cosLam;  //assumes |charge|==1 ; else 1.f/charge here
    jac(3, 1) = pz * invpt2;
    jac(4, 2) = 1.f;
    jac(5, 1) = -1.f;

    return jac;
  }

  bool TrackState::hasNanNSillyValues() const {
    bool is_silly = false;
    for (int i = 0; i < LL; ++i) {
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
