! RK3D (synthetic example case for MP-Estimator): field arrays.
! SMP FP32 sub-domain (ny = its own number of planes). Built without -r8.
module rk3d_fields32
  implicit none
  integer :: nx, ny, nz, nsteps, use_sponge
  real, allocatable, dimension(:,:,:,:) :: q, q_old, rhs
  real, allocatable, dimension(:,:,:) :: pres, visc, sponge
end module rk3d_fields32
