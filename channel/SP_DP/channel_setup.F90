! Half-channel example: input, grid, allocation and initial flow field.
subroutine read_input
  use channel_fields
  implicit none
  integer :: io
  namelist /channel/ nx, ny, nz, nsteps, nskip, nprint, nstat, re, mach, force, cfl
  nx = 256; ny = 256; nz = 256
  nsteps = 5000; nskip = 100; nprint = 500; nstat = 0
  re = 2800.0; mach = 0.3; force = 0.00413; cfl = 1.5
  open(newunit=io, file='input.nml', status='old', action='read')
  read(io, nml=channel)
  close(io)
  if (min(nx, ny, nz) < 4 .or. nsteps <= max(nskip, nstat)) stop 'input.nml: need nx, ny, nz >= 4 and nsteps > nskip, nstat'
end subroutine read_input

subroutine allocate_fields
  use channel_fields
  implicit none
  allocate(yc(ny), dyi(ny), dyfi(0:ny), stat(ny,6))
  allocate(rho(0:nx+1,0:ny+1,0:nz+1), u(0:nx+1,0:ny+1,0:nz+1), v(0:nx+1,0:ny+1,0:nz+1), w(0:nx+1,0:ny+1,0:nz+1))
  allocate(p(0:nx+1,0:ny+1,0:nz+1), t(0:nx+1,0:ny+1,0:nz+1), mu(0:nx+1,0:ny+1,0:nz+1))
  allocate(q(nx,ny,nz,5), q_old(nx,ny,nz,5), rhs(nx,ny,nz,5))
  allocate(fx(0:nx,ny,nz,5), fy(nx,0:ny,nz,5), fz(nx,ny,0:nz,5))
  allocate(ux(0:nx+1,0:ny+1,0:nz+1), uy(0:nx+1,0:ny+1,0:nz+1), uz(0:nx+1,0:ny+1,0:nz+1))
  allocate(vx(0:nx+1,0:ny+1,0:nz+1), vy(0:nx+1,0:ny+1,0:nz+1), vz(0:nx+1,0:ny+1,0:nz+1))
  allocate(wx(0:nx+1,0:ny+1,0:nz+1), wy(0:nx+1,0:ny+1,0:nz+1), wz(0:nx+1,0:ny+1,0:nz+1))
end subroutine allocate_fields

! Domain 2*pi x 1 x pi (x, y, z). Uniform in x and z, stretched towards the wall in y.
! Initial field: turbulent mean profile (Reichardt) plus large streamwise vortices and waves that trigger turbulence.
subroutine init_fields
  use channel_fields
  implicit none
  real, parameter :: stretch = 1.0
  real(8), parameter :: pi = 3.141592653589793d0
  real :: yf(0:ny), x, z, y, yp, retau, utau, c, nu, amp
  integer :: i, j, k
  dx = 2*pi/nx
  dz = pi/nz
  do j = 0, ny
    yf(j) = 1.0 - tanh(stretch*(1.0 - real(j)/ny))/tanh(stretch)
  end do
  do j = 1, ny
    yc(j) = 0.5*(yf(j-1) + yf(j))
    dyi(j) = 1.0/(yf(j) - yf(j-1))
  end do
  dyfi(0) = 0.5/yc(1)                            ! the wall and the symmetry plane are faces: mirrored ghost cells
  dyfi(ny) = 0.5/(1.0 - yc(ny))
  do j = 1, ny-1
    dyfi(j) = 1.0/(yc(j+1) - yc(j))
  end do

  rgas = 1.0/(gam*mach**2)                       ! scales: half height, bulk velocity, wall temperature
  cp = gam*rgas/(gam - 1.0)
  c = 1.0/mach
  nu = 1.0/re
  dt = cfl/((1.5 + c)/dx + (0.5 + c)*maxval(dyi) + (0.5 + c)/dz + 4.0*nu*(1.0/dx**2 + maxval(dyi)**2 + 1.0/dz**2))

  utau = sqrt(force)
  retau = utau*re
  amp = 0.15
  rho = 1.0; t = 1.0; p = rgas; u = 0.0; v = 0.0; w = 0.0; mu = nu
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        x = (i - 0.5)*dx; z = (k - 0.5)*dz; y = yc(j)
        yp = y*retau
        u(i,j,k) = utau*(2.5*log(1.0 + 0.41*yp) + 7.8*(1.0 - exp(-yp/11.0) - yp/11.0*exp(-0.33*yp))) &
                 + amp*sin(2.0*x)*cos(4.0*z)*sin(pi*y)
        v(i,j,k) = amp*sin(pi*y)**2*cos(4.0*z)*(1.0 + 0.3*sin(x))
        w(i,j,k) = -amp*0.25*pi*sin(2.0*pi*y)*sin(4.0*z)*(1.0 + 0.3*sin(x))
        q(i,j,k,1) = rho(i,j,k)
        q(i,j,k,2) = u(i,j,k)
        q(i,j,k,3) = v(i,j,k)
        q(i,j,k,4) = w(i,j,k)
        q(i,j,k,5) = rgas/(gam - 1.0) + 0.5*(u(i,j,k)**2 + v(i,j,k)**2 + w(i,j,k)**2)
      end do
    end do
  end do
  q_old = q; rhs = 0.0; fx = 0.0; fy = 0.0; fz = 0.0
  ux = 0.0; uy = 0.0; uz = 0.0; vx = 0.0; vy = 0.0; vz = 0.0; wx = 0.0; wy = 0.0; wz = 0.0
  stat = 0.0
  !$acc enter data copyin(yc, dyi, dyfi, stat, rho, u, v, w, p, t, mu, q, q_old, rhs, fx, fy, fz)
  !$acc enter data copyin(ux, uy, uz, vx, vy, vz, wx, wy, wz)
end subroutine init_fields
