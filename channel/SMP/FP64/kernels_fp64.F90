! Half-channel example, SMP source: GPU kernels of the FP64 block (the planes next to the wall).
! Same equations as SP_DP/channel_kernels.F90. Differences: `ny` is the number of planes of this block, all kernels run
! on queue 1, and set_bcs / set_gradient_bcs take the interface ghost layer from q_ghost (filled in smp_exchange.F90).
subroutine save_old_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k, m
  !$acc parallel loop collapse(4) default(present) async(1)
  do m = 1, 5
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          q_old(i,j,k,m) = q(i,j,k,m)
        end do
      end do
    end do
  end do
end subroutine save_old_fp64

subroutine compute_primitives_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k
  real :: ri
  !$acc parallel loop collapse(3) default(present) private(ri) async(1)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        ri = 1.0/q(i,j,k,1)
        rho(i,j,k) = q(i,j,k,1)
        u(i,j,k) = q(i,j,k,2)*ri
        v(i,j,k) = q(i,j,k,3)*ri
        w(i,j,k) = q(i,j,k,4)*ri
        p(i,j,k) = (gam - 1.0)*(q(i,j,k,5) - 0.5*ri*(q(i,j,k,2)**2 + q(i,j,k,3)**2 + q(i,j,k,4)**2))
        t(i,j,k) = p(i,j,k)*ri/rgas
      end do
    end do
  end do
end subroutine compute_primitives_fp64

! Ghost cells: periodic in x and z, no-slip isothermal wall at the bottom, interface to the FP32 block at the top.
subroutine set_bcs_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k
  real :: ri
  !$acc parallel loop collapse(2) default(present) async(1)
  do k = 1, nz
    do j = 1, ny
      rho(0,j,k) = rho(nx,j,k)
      rho(nx+1,j,k) = rho(1,j,k)
      u(0,j,k) = u(nx,j,k)
      u(nx+1,j,k) = u(1,j,k)
      v(0,j,k) = v(nx,j,k)
      v(nx+1,j,k) = v(1,j,k)
      w(0,j,k) = w(nx,j,k)
      w(nx+1,j,k) = w(1,j,k)
      p(0,j,k) = p(nx,j,k)
      p(nx+1,j,k) = p(1,j,k)
      t(0,j,k) = t(nx,j,k)
      t(nx+1,j,k) = t(1,j,k)
    end do
  end do
  !$acc parallel loop collapse(2) default(present) async(1)
  do j = 1, ny
    do i = 1, nx
      rho(i,j,0) = rho(i,j,nz)
      rho(i,j,nz+1) = rho(i,j,1)
      u(i,j,0) = u(i,j,nz)
      u(i,j,nz+1) = u(i,j,1)
      v(i,j,0) = v(i,j,nz)
      v(i,j,nz+1) = v(i,j,1)
      w(i,j,0) = w(i,j,nz)
      w(i,j,nz+1) = w(i,j,1)
      p(i,j,0) = p(i,j,nz)
      p(i,j,nz+1) = p(i,j,1)
      t(i,j,0) = t(i,j,nz)
      t(i,j,nz+1) = t(i,j,1)
    end do
  end do
  !$acc parallel loop collapse(2) default(present) private(ri) async(1)
  do k = 1, nz
    do i = 1, nx
      u(i,0,k) = -u(i,1,k)
      v(i,0,k) = -v(i,1,k)
      w(i,0,k) = -w(i,1,k)
      p(i,0,k) = p(i,1,k)
      t(i,0,k) = 2.0 - t(i,1,k)
      rho(i,0,k) = p(i,0,k)/(rgas*t(i,0,k))
      ri = 1.0/q_ghost(i,k,1)
      rho(i,ny+1,k) = q_ghost(i,k,1)
      u(i,ny+1,k) = q_ghost(i,k,2)*ri
      v(i,ny+1,k) = q_ghost(i,k,3)*ri
      w(i,ny+1,k) = q_ghost(i,k,4)*ri
      p(i,ny+1,k) = (gam - 1.0)*(q_ghost(i,k,5) - 0.5*ri*(q_ghost(i,k,2)**2 + q_ghost(i,k,3)**2 + q_ghost(i,k,4)**2))
      t(i,ny+1,k) = p(i,ny+1,k)*ri/rgas
    end do
  end do
end subroutine set_bcs_fp64

subroutine compute_visc_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k
  !$acc parallel loop collapse(3) default(present) async(1)
  do k = 0, nz+1
    do j = 0, ny+1
      do i = 0, nx+1
        mu(i,j,k) = t(i,j,k)**visc_exp/re
      end do
    end do
  end do
end subroutine compute_visc_fp64

subroutine compute_gradients_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k
  real :: hx, hz, hy
  hx = 0.5/dx
  hz = 0.5/dz
  !$acc parallel loop collapse(3) default(present) private(hy) async(1)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        hy = 1.0/(1.0/dyfi(j-1) + 1.0/dyfi(j))
        ux(i,j,k) = (u(i+1,j,k) - u(i-1,j,k))*hx
        uy(i,j,k) = (u(i,j+1,k) - u(i,j-1,k))*hy
        uz(i,j,k) = (u(i,j,k+1) - u(i,j,k-1))*hz
        vx(i,j,k) = (v(i+1,j,k) - v(i-1,j,k))*hx
        vy(i,j,k) = (v(i,j+1,k) - v(i,j-1,k))*hy
        vz(i,j,k) = (v(i,j,k+1) - v(i,j,k-1))*hz
        wx(i,j,k) = (w(i+1,j,k) - w(i-1,j,k))*hx
        wy(i,j,k) = (w(i,j+1,k) - w(i,j-1,k))*hy
        wz(i,j,k) = (w(i,j,k+1) - w(i,j,k-1))*hz
      end do
    end do
  end do
end subroutine compute_gradients_fp64

subroutine set_gradient_bcs_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k, im, ip, km, kp
  real :: hx, hz
  hx = 0.5/dx
  hz = 0.5/dz
  !$acc parallel loop collapse(2) default(present) async(1)
  do k = 1, nz
    do j = 1, ny
      ux(0,j,k) = ux(nx,j,k)
      ux(nx+1,j,k) = ux(1,j,k)
      uy(0,j,k) = uy(nx,j,k)
      uy(nx+1,j,k) = uy(1,j,k)
      uz(0,j,k) = uz(nx,j,k)
      uz(nx+1,j,k) = uz(1,j,k)
      vx(0,j,k) = vx(nx,j,k)
      vx(nx+1,j,k) = vx(1,j,k)
      vy(0,j,k) = vy(nx,j,k)
      vy(nx+1,j,k) = vy(1,j,k)
      vz(0,j,k) = vz(nx,j,k)
      vz(nx+1,j,k) = vz(1,j,k)
      wx(0,j,k) = wx(nx,j,k)
      wx(nx+1,j,k) = wx(1,j,k)
      wy(0,j,k) = wy(nx,j,k)
      wy(nx+1,j,k) = wy(1,j,k)
      wz(0,j,k) = wz(nx,j,k)
      wz(nx+1,j,k) = wz(1,j,k)
    end do
  end do
  !$acc parallel loop collapse(2) default(present) async(1)
  do j = 1, ny
    do i = 1, nx
      ux(i,j,0) = ux(i,j,nz)
      ux(i,j,nz+1) = ux(i,j,1)
      uy(i,j,0) = uy(i,j,nz)
      uy(i,j,nz+1) = uy(i,j,1)
      uz(i,j,0) = uz(i,j,nz)
      uz(i,j,nz+1) = uz(i,j,1)
      vx(i,j,0) = vx(i,j,nz)
      vx(i,j,nz+1) = vx(i,j,1)
      vy(i,j,0) = vy(i,j,nz)
      vy(i,j,nz+1) = vy(i,j,1)
      vz(i,j,0) = vz(i,j,nz)
      vz(i,j,nz+1) = vz(i,j,1)
      wx(i,j,0) = wx(i,j,nz)
      wx(i,j,nz+1) = wx(i,j,1)
      wy(i,j,0) = wy(i,j,nz)
      wy(i,j,nz+1) = wy(i,j,1)
      wz(i,j,0) = wz(i,j,nz)
      wz(i,j,nz+1) = wz(i,j,1)
    end do
  end do
  !$acc parallel loop collapse(2) default(present) private(im, ip, km, kp) async(1)
  do k = 1, nz
    do i = 1, nx
      ux(i,0,k) = -ux(i,1,k)
      vx(i,0,k) = -vx(i,1,k)
      vz(i,0,k) = -vz(i,1,k)
      wz(i,0,k) = -wz(i,1,k)
      im = merge(nx, i-1, i == 1)                ! periodic neighbours inside the ghost layer
      ip = merge(1, i+1, i == nx)
      km = merge(nz, k-1, k == 1)
      kp = merge(1, k+1, k == nz)
      ux(i,ny+1,k) = (u(ip,ny+1,k) - u(im,ny+1,k))*hx
      vx(i,ny+1,k) = (v(ip,ny+1,k) - v(im,ny+1,k))*hx
      vz(i,ny+1,k) = (v(i,ny+1,kp) - v(i,ny+1,km))*hz
      wz(i,ny+1,k) = (w(i,ny+1,kp) - w(i,ny+1,km))*hz
    end do
  end do
end subroutine set_gradient_bcs_fp64

! Total (convective - viscous) flux through the faces i+1/2, j+1/2 and k+1/2.
! Normal derivatives are taken across the face, tangential ones are averaged from the cell centres.
subroutine compute_fluxes_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k
  real :: uf, vf, wf, mf, pf, hf, muf, dun, dvn, dwn, dtn, div, t1, t2, t3
  !$acc parallel loop collapse(3) default(present) private(uf, vf, wf, mf, pf, hf, muf, dun, dvn, dwn, dtn, div, t1, t2, t3) async(1)
  do k = 1, nz
    do j = 1, ny
      do i = 0, nx
        uf = 0.5*(u(i,j,k) + u(i+1,j,k))
        vf = 0.5*(v(i,j,k) + v(i+1,j,k))
        wf = 0.5*(w(i,j,k) + w(i+1,j,k))
        pf = 0.5*(p(i,j,k) + p(i+1,j,k))
        muf = 0.5*(mu(i,j,k) + mu(i+1,j,k))
        mf = 0.5*(rho(i,j,k) + rho(i+1,j,k))*uf
        hf = 0.5*(cp*(t(i,j,k) + t(i+1,j,k)) + 0.5*(u(i,j,k)**2 + v(i,j,k)**2 + w(i,j,k)**2 &
             + u(i+1,j,k)**2 + v(i+1,j,k)**2 + w(i+1,j,k)**2))
        dun = (u(i+1,j,k) - u(i,j,k))*1.0/dx
        dvn = (v(i+1,j,k) - v(i,j,k))*1.0/dx
        dwn = (w(i+1,j,k) - w(i,j,k))*1.0/dx
        dtn = (t(i+1,j,k) - t(i,j,k))*1.0/dx
        div = dun + 0.5*(vy(i,j,k) + vy(i+1,j,k) + wz(i,j,k) + wz(i+1,j,k))
        t1 = muf*(2.0*dun - 2.0/3.0*div)
        t2 = muf*(dvn + 0.5*(uy(i,j,k) + uy(i+1,j,k)))
        t3 = muf*(dwn + 0.5*(uz(i,j,k) + uz(i+1,j,k)))
        fx(i,j,k,1) = mf
        fx(i,j,k,2) = mf*uf - t1 + pf
        fx(i,j,k,3) = mf*vf - t2
        fx(i,j,k,4) = mf*wf - t3
        fx(i,j,k,5) = mf*hf - (uf*t1 + vf*t2 + wf*t3) - muf*cp/prandtl*dtn
      end do
    end do
  end do
  !$acc parallel loop collapse(3) default(present) private(uf, vf, wf, mf, pf, hf, muf, dun, dvn, dwn, dtn, div, t1, t2, t3) async(1)
  do k = 1, nz
    do j = 0, ny
      do i = 1, nx
        uf = 0.5*(u(i,j,k) + u(i,j+1,k))
        vf = 0.5*(v(i,j,k) + v(i,j+1,k))
        wf = 0.5*(w(i,j,k) + w(i,j+1,k))
        pf = 0.5*(p(i,j,k) + p(i,j+1,k))
        muf = 0.5*(mu(i,j,k) + mu(i,j+1,k))
        mf = 0.5*(rho(i,j,k) + rho(i,j+1,k))*vf
        hf = 0.5*(cp*(t(i,j,k) + t(i,j+1,k)) + 0.5*(u(i,j,k)**2 + v(i,j,k)**2 + w(i,j,k)**2 &
             + u(i,j+1,k)**2 + v(i,j+1,k)**2 + w(i,j+1,k)**2))
        dun = (u(i,j+1,k) - u(i,j,k))*dyfi(j)
        dvn = (v(i,j+1,k) - v(i,j,k))*dyfi(j)
        dwn = (w(i,j+1,k) - w(i,j,k))*dyfi(j)
        dtn = (t(i,j+1,k) - t(i,j,k))*dyfi(j)
        div = dvn + 0.5*(ux(i,j,k) + ux(i,j+1,k) + wz(i,j,k) + wz(i,j+1,k))
        t1 = muf*(dun + 0.5*(vx(i,j,k) + vx(i,j+1,k)))
        t2 = muf*(2.0*dvn - 2.0/3.0*div)
        t3 = muf*(dwn + 0.5*(vz(i,j,k) + vz(i,j+1,k)))
        fy(i,j,k,1) = mf
        fy(i,j,k,2) = mf*uf - t1
        fy(i,j,k,3) = mf*vf - t2 + pf
        fy(i,j,k,4) = mf*wf - t3
        fy(i,j,k,5) = mf*hf - (uf*t1 + vf*t2 + wf*t3) - muf*cp/prandtl*dtn
      end do
    end do
  end do
  !$acc parallel loop collapse(3) default(present) private(uf, vf, wf, mf, pf, hf, muf, dun, dvn, dwn, dtn, div, t1, t2, t3) async(1)
  do k = 0, nz
    do j = 1, ny
      do i = 1, nx
        uf = 0.5*(u(i,j,k) + u(i,j,k+1))
        vf = 0.5*(v(i,j,k) + v(i,j,k+1))
        wf = 0.5*(w(i,j,k) + w(i,j,k+1))
        pf = 0.5*(p(i,j,k) + p(i,j,k+1))
        muf = 0.5*(mu(i,j,k) + mu(i,j,k+1))
        mf = 0.5*(rho(i,j,k) + rho(i,j,k+1))*wf
        hf = 0.5*(cp*(t(i,j,k) + t(i,j,k+1)) + 0.5*(u(i,j,k)**2 + v(i,j,k)**2 + w(i,j,k)**2 &
             + u(i,j,k+1)**2 + v(i,j,k+1)**2 + w(i,j,k+1)**2))
        dun = (u(i,j,k+1) - u(i,j,k))*1.0/dz
        dvn = (v(i,j,k+1) - v(i,j,k))*1.0/dz
        dwn = (w(i,j,k+1) - w(i,j,k))*1.0/dz
        dtn = (t(i,j,k+1) - t(i,j,k))*1.0/dz
        div = dwn + 0.5*(ux(i,j,k) + ux(i,j,k+1) + vy(i,j,k) + vy(i,j,k+1))
        t1 = muf*(dun + 0.5*(wx(i,j,k) + wx(i,j,k+1)))
        t2 = muf*(dvn + 0.5*(wy(i,j,k) + wy(i,j,k+1)))
        t3 = muf*(2.0*dwn - 2.0/3.0*div)
        fz(i,j,k,1) = mf
        fz(i,j,k,2) = mf*uf - t1
        fz(i,j,k,3) = mf*vf - t2
        fz(i,j,k,4) = mf*wf - t3 + pf
        fz(i,j,k,5) = mf*hf - (uf*t1 + vf*t2 + wf*t3) - muf*cp/prandtl*dtn
      end do
    end do
  end do
end subroutine compute_fluxes_fp64

subroutine compute_rhs_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k, m
  real :: dxi, dzi
  dxi = 1.0/dx
  dzi = 1.0/dz
  !$acc parallel loop collapse(3) default(present) async(1)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        !$acc loop seq
        do m = 1, 5
          rhs(i,j,k,m) = -(fx(i,j,k,m) - fx(i-1,j,k,m))*dxi - (fy(i,j,k,m) - fy(i,j-1,k,m))*dyi(j) &
                         - (fz(i,j,k,m) - fz(i,j,k-1,m))*dzi
        end do
        rhs(i,j,k,2) = rhs(i,j,k,2) + force
        rhs(i,j,k,5) = rhs(i,j,k,5) + force*u(i,j,k)
      end do
    end do
  end do
end subroutine compute_rhs_fp64

subroutine update_solution_fp64(stage)
  use fields_fp64
  implicit none
  integer, intent(in) :: stage
  integer :: i, j, k, m
  real, parameter :: a(3) = (/ 0.0, 0.75, 1.0/3.0 /)
  real :: a0, a1
  a0 = a(stage)
  a1 = 1.0 - a0
  !$acc parallel loop collapse(4) default(present) async(1)
  do m = 1, 5
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          q(i,j,k,m) = a0*q_old(i,j,k,m) + a1*(q(i,j,k,m) + dt*rhs(i,j,k,m))
        end do
      end do
    end do
  end do
end subroutine update_solution_fp64

! Residual monitoring: sums over this block. smp_main waits for both queues and combines them.
subroutine monitoring_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k
  sum1 = 0.0
  sum2 = 0.0
  !$acc parallel loop collapse(3) default(present) copy(sum1, sum2) reduction(+:sum1, sum2) async(1)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        sum1 = sum1 + rhs(i,j,k,1)**2
        sum2 = sum2 + rhs(i,j,k,2)**2
      end do
    end do
  end do
end subroutine monitoring_fp64

! Running sums of the plane means of rho, u, uu, vv, ww, uv. Not part of the timed Runge-Kutta loop.
subroutine write_statistics_fp64
  use fields_fp64
  implicit none
  integer :: i, j, k
  real(8) :: s1, s2, s3, s4, s5, s6
  !$acc parallel loop gang default(present) private(s1, s2, s3, s4, s5, s6) async(1)
  do j = 1, ny
    s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0; s5 = 0.0; s6 = 0.0
    !$acc loop vector collapse(2) reduction(+:s1, s2, s3, s4, s5, s6)
    do k = 1, nz
      do i = 1, nx
        s1 = s1 + rho(i,j,k)
        s2 = s2 + u(i,j,k)
        s3 = s3 + real(u(i,j,k), 8)**2
        s4 = s4 + real(v(i,j,k), 8)**2
        s5 = s5 + real(w(i,j,k), 8)**2
        s6 = s6 + real(u(i,j,k), 8)*v(i,j,k)
      end do
    end do
    stat(j,1) = stat(j,1) + s1/(real(nx, 8)*nz)
    stat(j,2) = stat(j,2) + s2/(real(nx, 8)*nz)
    stat(j,3) = stat(j,3) + s3/(real(nx, 8)*nz)
    stat(j,4) = stat(j,4) + s4/(real(nx, 8)*nz)
    stat(j,5) = stat(j,5) + s5/(real(nx, 8)*nz)
    stat(j,6) = stat(j,6) + s6/(real(nx, 8)*nz)
  end do
end subroutine write_statistics_fp64
