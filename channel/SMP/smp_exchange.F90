! Half-channel example, SMP source: interface exchange, once per Runge-Kutta stage.
! Each block receives the first layer of the other block, converted to its own precision:
!   FP64 block: planes 1..ny64 | ghost layer <- first FP32 plane
!   FP32 block:   ghost layer  <- last FP64 plane | planes 1..ny32
! This is the only point where the two queues wait for each other.
subroutine exchange_interface
  use fields_fp64, only: nx, nz, ny64 => ny, q64 => q, ghost64 => q_ghost
  use fields_fp32, only: q32 => q, ghost32 => q_ghost
  implicit none
  integer :: i, k, m
  !$acc wait(1, 2)
  !$acc parallel loop collapse(3) default(present) async(1)
  do m = 1, 5
    do k = 1, nz
      do i = 1, nx
        ghost64(i,k,m) = real(q32(i,1,k,m), 8)
      end do
    end do
  end do
  !$acc parallel loop collapse(3) default(present) async(2)
  do m = 1, 5
    do k = 1, nz
      do i = 1, nx
        ghost32(i,k,m) = real(q64(i,ny64,k,m), 4)
      end do
    end do
  end do
  !$acc wait(1, 2)
end subroutine exchange_interface
