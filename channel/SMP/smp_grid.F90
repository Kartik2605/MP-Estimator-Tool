! Half-channel example, SMP source: input, global grid and initial flow. Runs on the CPU, always in FP64.
module smp_grid
  implicit none
  integer :: nxg, nyg, nzg, nsteps, nskip, nprint, nstat, nj_split
  real(8) :: reg, machg, forceg, cfl, dtg, dxg, dzg, rgasg
  real(8), allocatable, dimension(:) :: ycg, dyig, dyfig
  real(8), parameter :: pi = 3.141592653589793d0
contains

  subroutine read_input
    integer :: io, nx, ny, nz
    real(8) :: re, mach, force
    namelist /channel/ nx, ny, nz, nsteps, nskip, nprint, nstat, re, mach, force, cfl
    namelist /smp/ nj_split
    nx = 256; ny = 256; nz = 256
    nsteps = 5000; nskip = 100; nprint = 500; nstat = 0
    re = 2800d0; mach = 0.3d0; force = 0.00413d0; cfl = 1.5d0
    nj_split = 0
    open(newunit=io, file='input.nml', status='old', action='read')
    read(io, nml=channel)
    read(io, nml=smp)
    close(io)
    if (min(nx, ny, nz) < 4 .or. nsteps <= max(nskip, nstat)) stop 'input.nml: need nx, ny, nz >= 4 and nsteps > nskip, nstat'
    if (nj_split < 2 .or. nj_split > ny - 2) stop 'input.nml: need 2 <= nj_split <= ny-2 in &smp'
    nxg = nx; nyg = ny; nzg = nz; reg = re; machg = mach; forceg = force
  end subroutine read_input

  subroutine make_grid
    real(8), parameter :: stretch = 1d0
    real(8) :: yf(0:nyg), c, nu
    integer :: j
    allocate(ycg(nyg), dyig(nyg), dyfig(0:nyg))
    dxg = 2*pi/nxg
    dzg = pi/nzg
    do j = 0, nyg
      yf(j) = 1d0 - tanh(stretch*(1d0 - real(j, 8)/nyg))/tanh(stretch)
    end do
    do j = 1, nyg
      ycg(j) = 0.5d0*(yf(j-1) + yf(j))
      dyig(j) = 1d0/(yf(j) - yf(j-1))
    end do
    dyfig(0) = 0.5d0/ycg(1)
    dyfig(nyg) = 0.5d0/(1d0 - ycg(nyg))
    do j = 1, nyg-1
      dyfig(j) = 1d0/(ycg(j+1) - ycg(j))
    end do
    rgasg = 1d0/(1.4d0*machg**2)
    c = 1d0/machg
    nu = 1d0/reg
    dtg = cfl/((1.5d0 + c)/dxg + (0.5d0 + c)*maxval(dyig) + (0.5d0 + c)/dzg &
               + 4d0*nu*(1d0/dxg**2 + maxval(dyig)**2 + 1d0/dzg**2))
  end subroutine make_grid

  ! Same initial flow as init_fields in SP_DP/channel_setup.F90, for one cell of the global grid.
  subroutine initial_state(i, j, k, q)
    integer, intent(in) :: i, j, k
    real(8), intent(out) :: q(5)
    real(8), parameter :: amp = 0.15d0
    real(8) :: x, y, z, yp, utau
    x = (i - 0.5d0)*dxg; z = (k - 0.5d0)*dzg; y = ycg(j)
    utau = sqrt(forceg)
    yp = y*utau*reg
    q(1) = 1d0
    q(2) = utau*(2.5d0*log(1d0 + 0.41d0*yp) + 7.8d0*(1d0 - exp(-yp/11d0) - yp/11d0*exp(-0.33d0*yp))) &
           + amp*sin(2d0*x)*cos(4d0*z)*sin(pi*y)
    q(3) = amp*sin(pi*y)**2*cos(4d0*z)*(1d0 + 0.3d0*sin(x))
    q(4) = -amp*0.25d0*pi*sin(2d0*pi*y)*sin(4d0*z)*(1d0 + 0.3d0*sin(x))
    q(5) = rgasg/0.4d0 + 0.5d0*(q(2)**2 + q(3)**2 + q(4)**2)
  end subroutine initial_state
end module smp_grid
