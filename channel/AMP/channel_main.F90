! Half-channel example: main program with the timed Runge-Kutta loop.
!
! One time step:  save_old | RK stages + residual monitoring | write_statistics
!                            <------- wall-clock timer ----->
program channel_main
  use channel_fields
  use, intrinsic :: iso_fortran_env, only: int64, output_unit
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer :: it, stage, io
  integer(int64) :: c0, c1, rate
  real(8), allocatable :: trk(:)
  real(8) :: mean, sdev
  real :: res1, res2
  character(len=4) :: build

  build = 'amp'
  if (storage_size(rhs) == 64) build = 'fp64'
  if (storage_size(rho) == 32) build = 'fp32'
  call read_input
  call allocate_fields
  call init_fields
  allocate(trk(nsteps))
  call system_clock(count_rate=rate)
  print '(a,a,3(a,i0),a,es10.3)', ' half channel, build ', trim(build), ', grid ', nx, ' x ', ny, ' x ', nz, ', dt ', dt

  do it = 1, nsteps
    call save_old
    !$acc wait
    call system_clock(c0)
    do stage = 1, nstage
      call compute_primitives
      call set_bcs
      call compute_visc
      call compute_gradients
      call set_gradient_bcs
      call compute_fluxes
      call compute_rhs
      call update_solution(stage)
    end do
    call monitoring(res1, res2)
    !$acc wait
    call system_clock(c1)                        ! all kernels have finished
    trk(it) = real(c1 - c0, 8)/rate
    call write_statistics
    if (it == nstat) then                        ! drop the transient: the averages start after step nstat
      stat = 0.0
      !$acc update device(stat)
    end if
    if (mod(it, nprint) == 0 .or. it == 1) print '(a,i8,a,f9.4,a,2es11.3)', ' step ', it, '  time ', it*dt, '  residuals ', res1, res2
    flush(output_unit)
    if (.not. ieee_is_finite(res1 + res2)) stop 'solution diverged: lower cfl in input.nml'
  end do

  mean = sum(trk(nskip+1:))/(nsteps - nskip)
  sdev = sqrt(sum((trk(nskip+1:) - mean)**2)/(nsteps - nskip))
  open(newunit=io, file='rk_time_'//trim(build)//'.txt', status='replace')
  write(io, '(a,3(1x,i0))') '# grid', nx, ny, nz
  write(io, '(a,i0,a,i0)') '# wall-clock time of the RK loop, mean over steps ', nskip + 1, ' to ', nsteps
  write(io, '(a,es14.6,/,a,es14.6,/,a,es14.6,/,a,es14.6)') '# mean_s ', mean, '# std_s  ', sdev, &
    '# min_s  ', minval(trk(nskip+1:)), '# max_s  ', maxval(trk(nskip+1:))
  write(io, '(a)') '# columns: step t_RK_s'
  do it = 1, nsteps
    write(io, '(i8,es14.6)') it, trk(it)
  end do
  close(io)
  print '(a,f10.4,a,f8.4,a)', ' RK loop: ', 1e3*mean, ' ms per step (std ', 1e3*sdev, ' ms)'
  call write_output(build)
end program channel_main

! mean_profile_<build>.txt: mean velocity and Reynolds stresses in wall units, compare with reference/ (compare.py).
! log_omega_max.txt (FP64 build): plane maxima for the SMP split.
subroutine write_output(build)
  use channel_fields
  implicit none
  character(len=*), intent(in) :: build
  integer :: j, io
  real(8) :: rhow, utau, retau, s(6), om
  !$acc update self(stat, ux, uy, uz, vx, vy, vz, wx, wy, wz)
  stat = stat/(nsteps - nstat)
  rhow = stat(1,1)
  utau = sqrt(stat(1,2)/yc(1)/re/rhow)
  retau = rhow*utau*re
  open(newunit=io, file='mean_profile_'//trim(build)//'.txt', status='replace')
  write(io, '(a,f9.3)') '# Re_tau = ', retau
  write(io, '(a)') '# columns: y  y+  u+  urms+  vrms+  wrms+  uv+'
  do j = 1, ny
    s = stat(j,:)
    write(io, '(7es14.6)') yc(j), yc(j)*retau, s(2)/utau, sqrt(max(s(3) - s(2)**2, 0d0))/utau, sqrt(s(4))/utau, &
      sqrt(s(5))/utau, s(6)/utau**2
  end do
  close(io)
  if (trim(build) /= 'fp64') return
  open(newunit=io, file='log_omega_max.txt', status='replace')
  write(io, '(a)') '# j, max over the plane of log10(strain rate magnitude)'
  do j = 1, ny
    om = maxval(2.0*(ux(1:nx,j,1:nz)**2 + vy(1:nx,j,1:nz)**2 + wz(1:nx,j,1:nz)**2) + (uy(1:nx,j,1:nz) + vx(1:nx,j,1:nz))**2 &
              + (uz(1:nx,j,1:nz) + wx(1:nx,j,1:nz))**2 + (vz(1:nx,j,1:nz) + wy(1:nx,j,1:nz))**2)
    write(io, '(i6,f12.6)') j, 0.5d0*log10(max(om, 1d-60))
  end do
  close(io)
end subroutine write_output
