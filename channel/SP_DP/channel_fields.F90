! Half-channel example: grid, parameters and field arrays.
! Default `real` is FP64 when compiled with -r8 (make fp64) and FP32 without it (make fp32).
module channel_fields
  implicit none
  integer, parameter :: nstage = 3
  integer :: nx, ny, nz, nsteps, nskip, nprint, nstat
  real :: re, mach, force, cfl, dt, dx, dz
  real :: rgas, cp                               ! gas constant and specific heat (non-dimensional)
  real, parameter :: gam = 1.4, prandtl = 0.71, visc_exp = 0.7
  real, allocatable, dimension(:) :: yc, dyi, dyfi   ! cell centre, 1/cell height, 1/centre-to-centre distance
  real, allocatable, dimension(:,:,:) :: rho, u, v, w, p, t, mu
  real, allocatable, dimension(:,:,:,:) :: q, q_old, rhs
  real, allocatable, dimension(:,:,:,:) :: fx, fy, fz
  real, allocatable, dimension(:,:,:) :: ux, uy, uz, vx, vy, vz, wx, wy, wz
  real(8), allocatable, dimension(:,:) :: stat   ! running sums of the plane means of rho, u, uu, vv, ww, uv
end module channel_fields
