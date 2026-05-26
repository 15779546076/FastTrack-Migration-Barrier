Module grid
  Implicit None
  Private
  Public :: build_grid
Contains
  Subroutine build_grid(latvec, step, nxyz, fx, fy, fz)
    Implicit None
    Real(Kind=8), Intent(In) :: latvec(3,3)
    Real(Kind=8), Intent(In) :: step
    Integer, Intent(Out) :: nxyz(3)
    Real(Kind=8), Allocatable, Intent(Out) :: fx(:), fy(:), fz(:)

    Real(Kind=8) :: la, lb, lc
    Real(Kind=8) :: dx, dy, dz
    Integer :: i

    la = sqrt(sum(latvec(:,1)**2))
    lb = sqrt(sum(latvec(:,2)**2))
    lc = sqrt(sum(latvec(:,3)**2))

    nxyz(1) = max(2, int(la/step))
    nxyz(2) = max(2, int(lb/step))
    nxyz(3) = max(2, int(lc/step))

    dx = la/real(nxyz(1)-1,8)
    dy = lb/real(nxyz(2)-1,8)
    dz = lc/real(nxyz(3)-1,8)

    Allocate(fx(nxyz(1)))
    Allocate(fy(nxyz(2)))
    Allocate(fz(nxyz(3)))

    Do i=1,nxyz(1)
      fx(i) = real(i-1,8)/real(nxyz(1)-1,8)
    End Do
    Do i=1,nxyz(2)
      fy(i) = real(i-1,8)/real(nxyz(2)-1,8)
    End Do
    Do i=1,nxyz(3)
      fz(i) = real(i-1,8)/real(nxyz(3)-1,8)
    End Do
    
    Write(*,'(a,3(i0,1x))')   '         Dimensions: ', nxyz(:)
    Write(*,'(a,3(f0.2,1x))') '    step (Angstrom): ', dx, dy, dz
  End Subroutine build_grid
End Module grid
