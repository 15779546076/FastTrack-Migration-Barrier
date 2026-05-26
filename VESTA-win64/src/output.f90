Module output
  Use, Intrinsic :: ieee_arithmetic, Only: ieee_is_nan
  Implicit None
  Private
  Public :: write_grd

Contains
  Subroutine write_grd(latvec, nxyz, field)
    Implicit None
    Real(Kind=8), Intent(In) :: latvec(3,3)
    Integer, Intent(In) :: nxyz(3)
    Real(Kind=8), Intent(In) :: field(:, :, :)

    Integer :: ix, iy, iz
    Real(Kind=8) :: cellpars(6)
    Integer :: ios
    Character(Len=256) :: iomsg
    Real(Kind=8) :: max_val, v
    Logical :: has_value

    Call lat2cell(latvec, cellpars)

    If (nxyz(1) < 2 .Or. nxyz(2) < 2 .Or. nxyz(3) < 2) Then
      Error Stop 'Error: invalid grid dimensions (nxyz must be >= 2).'
    End If

    If (Size(field,1) < nxyz(1) .Or. Size(field,2) < nxyz(2) .Or. Size(field,3) < nxyz(3)) Then
      Error Stop 'Error: field shape is smaller than nxyz.'
    End If

    max_val = -huge(1D0)
    has_value = .False.
    Do ix = Lbound(field,1), Ubound(field,1)
      Do iy = Lbound(field,2), Ubound(field,2)
        Do iz = Lbound(field,3), Ubound(field,3)
          v = field(ix,iy,iz)
          If (.Not. ieee_is_nan(v)) Then
            If (v > max_val) max_val = v
            has_value = .True.
          End If
        End Do
      End Do
    End Do
    If (.Not. has_value) Then
      Error Stop 'Error: field contains only NaN values.'
    End If

    Open(1001, File="nepBVSE.grd", Status='replace', Action='write', Iostat=ios, Iomsg=iomsg)
    If (ios /= 0) Then
      Error Stop trim(iomsg)
    End If
    Write(1001,'(a)') '#BVSE'
    Write(1001,'(3es20.13,3f8.2)') cellpars(1), cellpars(2), cellpars(3), cellpars(4), cellpars(5), cellpars(6)
    Write(1001,'(3(i0,1x))') nxyz(1) - 1, nxyz(2) - 1, nxyz(3) - 1
    Do ix = 1, nxyz(1) - 1
      Do iy = 1, nxyz(2) - 1
        Do iz = 1, nxyz(3) - 1
          v = field(ix,iy,iz)
          If (ieee_is_nan(v)) v = max_val
          v = v - max_val
          Write(1001,'(es20.13)') v
        End Do
      End Do
    End Do
    Close(1001)
  End Subroutine write_grd

  Subroutine lat2cell(latvec, cellpars)
    Implicit None
    Real(Kind=8), Intent(In) :: latvec(3,3)
    Real(Kind=8), Intent(Out) :: cellpars(6)

    Real(Kind=8) :: ca, cb, cg
    Real(Kind=8), Parameter :: pi = acos(-1.D0) ! Pi (calculated at compile time)

    cellpars(1) = sqrt(sum(latvec(:,1)*latvec(:,1)))
    cellpars(2) = sqrt(sum(latvec(:,2)*latvec(:,2)))
    cellpars(3) = sqrt(sum(latvec(:,3)*latvec(:,3)))

    ca = dot_product(latvec(:,2),latvec(:,3))/(cellpars(2)*cellpars(3))
    cb = dot_product(latvec(:,1),latvec(:,3))/(cellpars(1)*cellpars(3))
    cg = dot_product(latvec(:,1),latvec(:,2))/(cellpars(1)*cellpars(2))

    ca = max(-1D0, min(1D0, ca))
    cb = max(-1D0, min(1D0, cb))
    cg = max(-1D0, min(1D0, cg))

    cellpars(4) = acos(ca) * 180D0 / pi
    cellpars(5) = acos(cb) * 180D0 / pi
    cellpars(6) = acos(cg) * 180D0 / pi
  End Subroutine lat2cell
End Module output
