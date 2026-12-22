! RK3D (synthetic example case for MP-Estimator): field arrays.
! AMP build: compiled with -r8; rhs and visc are stored in FP32 (real(4)), all arithmetic in FP64.
module rk3d_fields
  implicit none
  integer :: nx, ny, nz, nsteps, use_sponge
  real, allocatable, dimension(:,:,:,:) :: q, q_old
  real(4), allocatable, dimension(:,:,:,:) :: rhs
  real, allocatable, dimension(:,:,:) :: pres, sponge
  real(4), allocatable, dimension(:,:,:) :: visc
end module rk3d_fields
