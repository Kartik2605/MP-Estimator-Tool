! Half-channel example, SMP source: allocate the FP64 block and fill it from the global grid (planes j1 to j2).
subroutine setup_fp64(j1, j2)
  use fields_fp64
  use smp_grid, only: nxg, nzg, reg, forceg, dtg, dxg, dzg, rgasg, ycg, dyig, dyfig, initial_state
  implicit none
  integer, intent(in) :: j1, j2
  integer :: i, j, k
  real(8) :: qi(5)
  nx = nxg; ny = j2 - j1 + 1; nz = nzg
  re = reg; force = forceg; dt = dtg; dx = dxg; dz = dzg
  rgas = rgasg
  cp = gam*rgas/(gam - 1.0)
  allocate(yc(ny), dyi(ny), dyfi(0:ny), stat(ny,6), q_ghost(nx,nz,5))
  yc = ycg(j1:j2); dyi = dyig(j1:j2); dyfi = dyfig(j1-1:j2)
  allocate(rho(0:nx+1,0:ny+1,0:nz+1), u(0:nx+1,0:ny+1,0:nz+1), v(0:nx+1,0:ny+1,0:nz+1), w(0:nx+1,0:ny+1,0:nz+1))
  allocate(p(0:nx+1,0:ny+1,0:nz+1), t(0:nx+1,0:ny+1,0:nz+1), mu(0:nx+1,0:ny+1,0:nz+1))
  allocate(q(nx,ny,nz,5), q_old(nx,ny,nz,5), rhs(nx,ny,nz,5))
  allocate(fx(0:nx,ny,nz,5), fy(nx,0:ny,nz,5), fz(nx,ny,0:nz,5))
  allocate(ux(0:nx+1,0:ny+1,0:nz+1), uy(0:nx+1,0:ny+1,0:nz+1), uz(0:nx+1,0:ny+1,0:nz+1))
  allocate(vx(0:nx+1,0:ny+1,0:nz+1), vy(0:nx+1,0:ny+1,0:nz+1), vz(0:nx+1,0:ny+1,0:nz+1))
  allocate(wx(0:nx+1,0:ny+1,0:nz+1), wy(0:nx+1,0:ny+1,0:nz+1), wz(0:nx+1,0:ny+1,0:nz+1))
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        call initial_state(i, j + j1 - 1, k, qi)
        q(i,j,k,:) = qi
      end do
    end do
  end do
  rho = 1.0; t = 1.0; p = rgas; u = 0.0; v = 0.0; w = 0.0; mu = 1.0/re
  q_old = q; q_ghost = 0.0; rhs = 0.0; fx = 0.0; fy = 0.0; fz = 0.0; stat = 0.0
  ux = 0.0; uy = 0.0; uz = 0.0; vx = 0.0; vy = 0.0; vz = 0.0; wx = 0.0; wy = 0.0; wz = 0.0
  !$acc enter data copyin(yc, dyi, dyfi, stat, q_ghost, rho, u, v, w, p, t, mu, q, q_old, rhs, fx, fy, fz)
  !$acc enter data copyin(ux, uy, uz, vx, vy, vz, wx, wy, wz)
end subroutine setup_fp64
