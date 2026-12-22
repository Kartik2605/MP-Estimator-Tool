! RK3D: one iteration = save_old, then per stage: pressure, viscosity, rhs, update.
subroutine fp32_save_old
  use rk3d_fields32
  implicit none
  integer :: i, j, k, m
  !$acc parallel loop collapse(4) present(q, q_old)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        do m = 1, 5
          q_old(m,i,j,k) = q(m,i,j,k)
        end do
      end do
    end do
  end do
end subroutine fp32_save_old

subroutine fp32_compute_pressure
  use rk3d_fields32
  implicit none
  integer :: i, j, k
  !$acc parallel loop collapse(3) present(q, pres)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        pres(i,j,k) = 0.4d0*(q(5,i,j,k) - 0.5d0*(q(2,i,j,k)**2 + q(3,i,j,k)**2 + q(4,i,j,k)**2)/q(1,i,j,k))
      end do
    end do
  end do
end subroutine fp32_compute_pressure

subroutine fp32_compute_visc
  use rk3d_fields32
  implicit none
  integer :: i, j, k
  real :: temp(nx,ny,nz)
  !$acc data create(temp)
  !$acc parallel loop collapse(3) present(q, pres)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        temp(i,j,k) = pres(i,j,k)/q(1,i,j,k)
      end do
    end do
  end do
  !$acc parallel loop collapse(3) present(visc)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        visc(i,j,k) = 1.0d-3*temp(i,j,k)**0.76d0
      end do
    end do
  end do
  !$acc end data
end subroutine fp32_compute_visc

subroutine fp32_compute_rhs
  use rk3d_fields32
  implicit none
  integer :: i, j, k, m
  !$acc parallel loop collapse(3) present(q, pres, visc, rhs)
  do k = 2, nz-1
    do j = 2, ny-1
      do i = 2, nx-1
        do m = 1, 5
          rhs(m,i,j,k) = 0.5d0*(q(m,i+1,j,k) - q(m,i-1,j,k) + q(m,i,j+1,k) - q(m,i,j-1,k) &
                       + q(m,i,j,k+1) - q(m,i,j,k-1)) &
                       + visc(i,j,k)*(q(m,i+1,j,k) + q(m,i-1,j,k) - 2.0d0*q(m,i,j,k))
          if (use_sponge .eq. 1) rhs(m,i,j,k) = rhs(m,i,j,k) - sponge(i,j,k)*q(m,i,j,k)
        end do
        rhs(5,i,j,k) = rhs(5,i,j,k) - (pres(i+1,j,k) - pres(i-1,j,k))
      end do
    end do
  end do
end subroutine fp32_compute_rhs

subroutine fp32_update_solution(alpha)
  use rk3d_fields32
  implicit none
  real, intent(in) :: alpha
  integer :: i, j, k, m
  !$acc parallel loop collapse(4) present(q, q_old, rhs)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        do m = 1, 5
          q(m,i,j,k) = q_old(m,i,j,k) + alpha*rhs(m,i,j,k)
        end do
      end do
    end do
  end do
end subroutine fp32_update_solution

subroutine fp32_write_statistics
  use rk3d_fields32
  implicit none
  integer :: i, j, k
  real :: qsum
  qsum = 0.0d0
  !$acc parallel loop collapse(3) reduction(+:qsum) present(q)
  do k = 1, nz
    do j = 1, ny
      do i = 1, nx
        qsum = qsum + q(1,i,j,k)
      end do
    end do
  end do
end subroutine fp32_write_statistics
