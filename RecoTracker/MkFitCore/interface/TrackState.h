#ifndef RecoTracker_MkFitCore_interface_TrackState_h
#define RecoTracker_MkFitCore_interface_TrackState_h

#include "RecoTracker/MkFitCore/interface/Config.h"
#include "RecoTracker/MkFitCore/interface/MatrixSTypes.h"
#include "RecoTracker/MkFitCore/interface/MathInlineFunctions.h"

#include <cmath>

namespace mkfit {

  class TrackErrCCS;

  //==============================================================================
  // TrackState
  //==============================================================================

  struct TrackState {
  public:
    TrackState() : charge(0), valid(true) {}
    TrackState(int charge, const SVector3& pos, const SVector3& mom, const SMatrixSym55& err)
        : parameters(SVector6(pos.At(0), pos.At(1), pos.At(2), mom.At(0), mom.At(1), mom.At(2))),
          errors(err),
          charge(charge),
          valid(true) {}
    SVector3 position() const { return SVector3(parameters[0], parameters[1], parameters[2]); }
    SVector6 parameters;
    SMatrixSym55 errors;
    short charge;
    bool valid;

    // Access for packing into Matriplexes
    const float* parArray() const { return parameters.Array(); }
    const float* errArray() const { return errors.Array(); }
    // And non-const for copying back out.
    float* parArray_nc() { return parameters.Array(); }
    float* errArray_nc() { return errors.Array(); }

    // track state position
    float x() const { return parameters.At(0); }
    float y() const { return parameters.At(1); }
    float z() const { return parameters.At(2); }
    float posR() const { return getHypot(x(), y()); }
    float posRsq() const { return x() * x() + y() * y(); }
    float posPhi() const { return getPhi(x(), y()); }
    float posEta() const { return getEta(posR(), z()); }

    // The errors are the curvilinear covariance (q/p, lambda, phi, x_perp, y_perp); the parameters are CCS (x, y, z,
    // 1/pT, phi, theta). errCCS() gives the CCS covariance on a plane through the state's point, see TrackErrCCS;
    // the normal momDir() gives it on the plane perpendicular to the track.
    TrackErrCCS errCCS(const SVector3& plane_normal) const;
    // Sets the errors from a CCS covariance, at this state's CCS parameters and charge.
    void setErrorsFromCCS(const SMatrixSym66& ccs);

    // track state momentum
    float invpT() const { return parameters.At(3); }
    float momPhi() const { return parameters.At(4); }
    float theta() const { return parameters.At(5); }
    float pT() const { return std::abs(1.f / parameters.At(3)); }
    float px() const { return pT() * std::cos(parameters.At(4)); }
    float py() const { return pT() * std::sin(parameters.At(4)); }
    float pz() const { return pT() / std::tan(parameters.At(5)); }
    float momEta() const { return getEta(theta()); }
    float p() const { return pT() / std::sin(parameters.At(5)); }
    // Unit vector along the momentum.
    SVector3 momDir() const {
      const float sinT = std::sin(theta());
      return SVector3(sinT * std::cos(momPhi()), sinT * std::sin(momPhi()), std::cos(theta()));
    }

    // The conversions of the parameters below leave the (curvilinear) errors as they are. The Jacobians are for
    // a caller that converts a covariance of its own.
    void convertFromCartesianToCCS();
    SMatrix66 jacobianCartesianToCCS(float px, float py, float pz) const;

    void convertFromGlbCurvilinearToCCS();
    void convertFromCCSToGlbCurvilinear();
    //last row/column are zeros
    SMatrix66 jacobianCCSToCurvilinear(float invpt, float cosP, float sinP, float cosT, float sinT, short charge) const;

    bool hasNanNSillyValues() const;
  };

  //==============================================================================
  // TrackErrCCS
  //==============================================================================

  // The covariance of a TrackState in CCS coordinates (x, y, z, 1/pT, phi, theta) on the plane through its point
  // with normal n, computed from its curvilinear covariance by TrackState::errCCS(n). A curvilinear state has no
  // position spread along the track. On the plane, a curvilinear position offset d moves along the track direction
  // t by ds = -(n.d) / (n.t), and phi turns with the track over ds in the field Bz at the state's point
  // (Config::bFieldFromZR()); 1/pT and theta do not change. n need not be a unit vector; for |n.t| below 1e-6 |n|
  // the plane is taken at that limit. With n = t (TrackState::momDir()) ds is zero and the position spread stays
  // perpendicular to the track. A barrel layer at the state's point has n = (x, y, 0), a disk n = (0, 0, 1).
  class TrackErrCCS {
  public:
    TrackErrCCS(const TrackState& s, const SVector3& plane_normal);

    float operator()(int i, int j) const { return m_cov.At(i, j); }
    const SMatrixSym66& matrix() const { return m_cov; }
    // Variance of the path length ds from the curvilinear state to the plane.
    float varPath() const { return m_var_ds; }

    // Momentum errors.
    float einvpT() const { return sigma(3); }
    float epT() const { return sigma(3) / (m_invpt * m_invpt); }
    float emomPhi() const { return sigma(4); }
    float etheta() const { return sigma(5); }
    float emomEta() const { return sigma(5) / std::sin(m_theta); }

    // Position errors on the plane: x, y, z, the transverse radius, and the azimuth of the position. eposR() and
    // eposPhi() take the variance of their combination of Jacobian rows from the curvilinear covariance, which avoids
    // the cancellation that combining the CCS elements has when ds is large (a plane nearly parallel to the track).
    // A curvilinear covariance that is not positive semi-definite can give a negative variance, and then NaN.
    float exx() const { return sigma(0); }
    float eyy() const { return sigma(1); }
    float ezz() const { return sigma(2); }
    float eposR() const;
    float eposPhi() const;

  private:
    float sigma(int i) const { return std::sqrt(m_cov.At(i, i)); }
    float sigmaOfRows(const float a[5]) const;

    float m_jac[6][5];  // Jacobian from curvilinear to CCS on the plane
    SMatrixSym55 m_curv;
    SMatrixSym66 m_cov;
    float m_var_ds;
    float m_x, m_y, m_invpt, m_theta;
  };

  inline TrackErrCCS TrackState::errCCS(const SVector3& plane_normal) const { return TrackErrCCS(*this, plane_normal); }

}  // namespace mkfit

#endif  // RecoTracker_MkFitCore_interface_TrackState_h
