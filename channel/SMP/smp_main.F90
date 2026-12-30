! Half-channel example, SMP source: main program with the timed Runge-Kutta loop.
! Planes 1..nj_split are solved in FP64 (folder FP64), the others in FP32 (folder FP32), at the same time on one GPU.
!
! One time step:  save_old | RK stages + residual monitoring | write_statistics
!                            <------- wall-clock timer ----->
program smp_main
  use smp_grid
  use fields_fp64, only: a1 => sum1, a2 => sum2, stat64 => stat
  use fields_fp32, only: b1 => sum1, b2 => sum2, stat32 => stat
  use, intrinsic :: iso_fortran_env, only: int64, output_unit
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  integer, parameter :: nstage = 3
  integer :: it, stage, io
  integer(int64) :: c0, c1, rate
  real(8), allocatable :: trk(:)
  real(8) :: mean, sdev, res1, res2

  call read_input
  call make_grid
  call setup_fp64(1, nj_split)
  call setup_fp32(nj_split + 1, nyg)
  allocate(trk(nsteps))
  call system_clock(count_rate=rate)
  print '(3(a,i0),a,es10.3)', ' half channel, build smp, grid ', nxg, ' x ', nyg, ' x ', nzg, ', dt ', dtg
  print '(3(a,i0))', ' FP64 planes 1 to ', nj_split, ', FP32 planes ', nj_split + 1, ' to ', nyg

  do it = 1, nsteps
    call save_old_fp64
    call save_old_fp32
    !$acc wait
    call system_clock(c0)
    do stage = 1, nstage
      call exchange_interface
      call compute_primitives_fp64               ! FP64 block, queue 1
      call set_bcs_fp64
      call compute_visc_fp64
      call compute_gradients_fp64
      call set_gradient_bcs_fp64
      call compute_fluxes_fp64
      call compute_rhs_fp64
      call update_solution_fp64(stage)
      call compute_primitives_fp32               ! FP32 block, queue 2
      call set_bcs_fp32
      call compute_visc_fp32
      call compute_gradients_fp32
      call set_gradient_bcs_fp32
      call compute_fluxes_fp32
      call compute_rhs_fp32
      call update_solution_fp32(stage)
    end do
    call monitoring_fp64
    call monitoring_fp32
    !$acc wait
    call system_clock(c1)                        ! all kernels of both blocks have finished
    trk(it) = real(c1 - c0, 8)/rate
    res1 = sqrt((a1 + real(b1, 8))/(real(nxg, 8)*nyg*nzg))
    res2 = sqrt((a2 + real(b2, 8))/(real(nxg, 8)*nyg*nzg))
    call write_statistics_fp64
    call write_statistics_fp32
    if (it == nstat) then                        ! drop the transient: the averages start after step nstat
      !$acc wait
      stat64 = 0d0
      stat32 = 0d0
      !$acc update device(stat64, stat32)
    end if
    if (mod(it, nprint) == 0 .or. it == 1) print '(a,i8,a,f9.4,a,2es11.3)', ' step ', it, '  time ', it*dtg, '  residuals ', res1, res2
    flush(output_unit)
    if (.not. ieee_is_finite(res1 + res2)) stop 'solution diverged: lower cfl in input.nml'
  end do
  !$acc wait

  mean = sum(trk(nskip+1:))/(nsteps - nskip)
  sdev = sqrt(sum((trk(nskip+1:) - mean)**2)/(nsteps - nskip))
  open(newunit=io, file='rk_time_smp.txt', status='replace')
  write(io, '(a,3(1x,i0),a,i0)') '# grid', nxg, nyg, nzg, '   nj_split ', nj_split
  write(io, '(a,i0,a,i0)') '# wall-clock time of the RK loop, mean over steps ', nskip + 1, ' to ', nsteps
  write(io, '(a,es14.6,/,a,es14.6,/,a,es14.6,/,a,es14.6)') '# mean_s ', mean, '# std_s  ', sdev, &
    '# min_s  ', minval(trk(nskip+1:)), '# max_s  ', maxval(trk(nskip+1:))
  write(io, '(a)') '# columns: step t_RK_s'
  do it = 1, nsteps
    write(io, '(i8,es14.6)') it, trk(it)
  end do
  close(io)
  print '(a,f10.4,a,f8.4,a)', ' RK loop: ', 1e3*mean, ' ms per step (std ', 1e3*sdev, ' ms)'
  call write_output
end program smp_main

! mean_profile_smp.txt: mean velocity and Reynolds stresses in wall units, both blocks in one file.
subroutine write_output
  use smp_grid
  use fields_fp64, only: stat64 => stat
  use fields_fp32, only: stat32 => stat
  implicit none
  integer :: j, io
  real(8) :: stat(nyg,6), s(6), rhow, utau, retau
  !$acc update self(stat64, stat32)
  stat(1:nj_split,:) = stat64
  stat(nj_split+1:nyg,:) = stat32
  stat = stat/(nsteps - nstat)
  rhow = stat(1,1)
  utau = sqrt(stat(1,2)/ycg(1)/reg/rhow)
  retau = rhow*utau*reg
  open(newunit=io, file='mean_profile_smp.txt', status='replace')
  write(io, '(a,f9.3)') '# Re_tau = ', retau
  write(io, '(a)') '# columns: y  y+  u+  urms+  vrms+  wrms+  uv+'
  do j = 1, nyg
    s = stat(j,:)
    write(io, '(7es14.6)') ycg(j), ycg(j)*retau, s(2)/utau, sqrt(max(s(3) - s(2)**2, 0d0))/utau, sqrt(s(4))/utau, &
      sqrt(s(5))/utau, s(6)/utau**2
  end do
  close(io)
end subroutine write_output
