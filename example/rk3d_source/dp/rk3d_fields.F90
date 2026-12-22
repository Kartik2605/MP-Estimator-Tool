! RK3D (synthetic example case for MP-Estimator): field arrays.
! DP build: compiled with -r8, so default `real` is 8 bytes.
module rk3d_fields
  implicit none
  integer :: nx, ny, nz, nsteps, use_sponge
  real, allocatable, dimension(:,:,:,:) :: q, q_old, rhs
  real, allocatable, dimension(:,:,:) :: pres, visc, sponge
end module rk3d_fields
