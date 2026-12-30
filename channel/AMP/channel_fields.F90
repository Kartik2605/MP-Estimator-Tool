! Half-channel example, AMP source. The only difference from SP_DP is in this file:
! the arrays declared real(4) are stored in FP32, all else is FP64 (-r8).
module channel_fields
  implicit none
  integer, parameter :: nstage = 3
  integer :: nx, ny, nz, nsteps, nskip, nprint, nstat
  real :: re, mach, force, cfl, dt, dx, dz
  real :: rgas, cp                               ! gas constant and specific heat (non-dimensional)
  real, parameter :: gam = 1.4, prandtl = 0.71, visc_exp = 0.7
  real, allocatable, dimension(:) :: yc, dyi, dyfi   ! cell centre, 1/cell height, 1/centre-to-centre distance
  real, allocatable, dimension(:,:,:) :: rho, u, v, w, p, t, mu
  real(4), allocatable, dimension(:,:,:,:) :: q, q_old, rhs
  real(4), allocatable, dimension(:,:,:,:) :: fx, fy, fz
  real(4), allocatable, dimension(:,:,:) :: ux, uy, uz, vx, vy, vz, wx, wy, wz
  real(8), allocatable, dimension(:,:) :: stat   ! running sums of the plane means of rho, u, uu, vv, ww, uv
end module channel_fields
