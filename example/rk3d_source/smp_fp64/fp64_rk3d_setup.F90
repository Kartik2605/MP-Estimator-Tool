! RK3D: allocation and device residency.
subroutine fp64_allocate_fields
  use rk3d_fields64
  implicit none
  allocate(q(5,nx,ny,nz), q_old(5,nx,ny,nz), rhs(5,nx,ny,nz))
  allocate(pres(nx,ny,nz), visc(nx,ny,nz))
  !$acc enter data create(q, q_old, rhs, pres, visc)
  if (use_sponge .eq. 1) then
    allocate(sponge(nx,ny,nz))
    !$acc enter data create(sponge)
  end if
end subroutine fp64_allocate_fields
