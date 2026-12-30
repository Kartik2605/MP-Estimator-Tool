! Half-channel example, SMP source: arrays of the FP32 block (the planes away from the wall). Compiled without -r8: default `real` is FP32.
module fields_fp32
  implicit none
  integer :: nx, ny, nz                          ! ny = planes of this block
  real :: re, force, dt, dx, dz
  real :: rgas, cp                               ! gas constant and specific heat (non-dimensional)
  real, parameter :: gam = 1.4, prandtl = 0.71, visc_exp = 0.7
  real, allocatable, dimension(:) :: yc, dyi, dyfi   ! cell centre, 1/cell height, 1/centre-to-centre distance
  real, allocatable, dimension(:,:,:) :: rho, u, v, w, p, t, mu
  real, allocatable, dimension(:,:,:,:) :: q, q_old, rhs
  real, allocatable, dimension(:,:,:,:) :: fx, fy, fz
  real, allocatable, dimension(:,:,:) :: ux, uy, uz, vx, vy, vz, wx, wy, wz
  real, allocatable, dimension(:,:,:) :: q_ghost ! conservative variables of the neighbour block next to the interface
  real :: sum1, sum2                             ! residual sums
  real(8), allocatable, dimension(:,:) :: stat   ! running sums of the plane means of rho, u, uu, vv, ww, uv
end module fields_fp32
