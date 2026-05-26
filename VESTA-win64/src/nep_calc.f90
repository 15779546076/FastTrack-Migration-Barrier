Module nep_calc
  Use iso_c_binding, Only: c_associated, c_char, c_double, c_int, c_null_char, c_null_ptr, c_ptr
  Implicit None
  Private
  Public :: calc_grid_energy

  Interface
    Function nep_new(filename, len) Bind (C, Name='nep_new')
      Use iso_c_binding, Only: c_char, c_int, c_ptr
      Type (c_ptr) :: nep_new
      Character (Kind=c_char), Dimension (*), Intent (In) :: filename
      Integer (Kind=c_int), Value :: len
    End Function nep_new

    Subroutine nep_delete(ptr) Bind (C, Name='nep_delete')
      Use iso_c_binding, Only: c_ptr
      Type (c_ptr), Value :: ptr
    End Subroutine nep_delete

    Subroutine nep_compute(ptr, n_atoms, type_arr, box, ipos, potential, force, virial) Bind (C, Name='nep_compute')
      Use iso_c_binding, Only: c_double, c_int, c_ptr
      Type (c_ptr), Value :: ptr
      Integer (Kind=c_int), Value :: n_atoms
      Integer (Kind=c_int), Dimension (*), Intent (In) :: type_arr
      Real (Kind=c_double), Dimension (*), Intent (In) :: box
      Real (Kind=c_double), Dimension (*), Intent (In) :: ipos
      Real (Kind=c_double), Dimension (*), Intent (Out) :: potential
      Real (Kind=c_double), Dimension (*), Intent (Out) :: force
      Real (Kind=c_double), Dimension (*), Intent (Out) :: virial
    End Subroutine nep_compute
  End Interface

Contains
  Subroutine nep_init(ptr)
    Implicit None
    Type(c_ptr), Intent(Out) :: ptr
  
! ---------------------------------------------------------
! 4. Initialize NEP
! ---------------------------------------------------------
    Write (*, '(a)')
    Write (*, '(a)') '=================== Information From NEP ======================='
    ptr = nep_new('nep.txt'//c_null_char, 7)
    If (.Not. c_associated(ptr)) Then
      Write (*, '(a)') 'Error: make sure nep.txt exists.'
      Stop
    End If
    Write (*, '(a)') '================================================================'
    Write (*, '(a)')
  End Subroutine nep_init

  Subroutine nep_finalize(ptr)
    Implicit None
    Type(c_ptr), Intent(InOut) :: ptr
    If (c_associated(ptr)) Then
      Call nep_delete(ptr)
      ptr = c_null_ptr
    End If
  End Subroutine nep_finalize

  Subroutine prepare_insert_context(latvec, elements, nat, ipos, symbol, n_atoms, types, box_flat, pos_flat, potential, force, virial)
    Implicit None
    Real(Kind=8), Intent(In) :: latvec(3,3)
    Character(Len=3), Intent(In) :: elements(:)
    Integer, Intent(In) :: nat(:)
    Real(Kind=8), Intent(In) :: ipos(:, :)       ! Cartesian Angstrom
    Character(Len=*), Intent(In) :: symbol
    Integer(Kind=c_int), Intent(Out) :: n_atoms
    Integer(Kind=c_int), Allocatable, Intent(Out) :: types(:)
    Real(Kind=c_double), Allocatable, Intent(Out) :: box_flat(:)
    Real(Kind=c_double), Allocatable, Intent(Out) :: pos_flat(:)
    Real(Kind=c_double), Allocatable, Intent(Out) :: potential(:)
    Real(Kind=c_double), Allocatable, Intent(Out) :: force(:)
    Real(Kind=c_double), Allocatable, Intent(Out) :: virial(:)

    Integer :: ntypes, natoms_fw
    Integer :: i, j, t, t_insert
    Integer(Kind=c_int), Allocatable :: type_of_atom(:)
    Integer :: idx

    ntypes = Size(elements)
    natoms_fw = Size(ipos,2)
    n_atoms = natoms_fw + 1

    Allocate(types(n_atoms))
    Allocate(box_flat(9))
    Allocate(pos_flat(3*n_atoms))
    Allocate(potential(n_atoms))
    Allocate(force(3*n_atoms))
    Allocate(virial(9*n_atoms))
    Allocate(type_of_atom(natoms_fw))


    idx = 0
    Do t=1,Size(nat)
      Do j=1,nat(t)
        idx = idx + 1
        type_of_atom(idx) = t - 1
      End Do
    End Do
    Do i=1,natoms_fw
      types(i) = type_of_atom(i)
    End Do
    
    t_insert = -1
    Do t=1,ntypes
      If (trim(elements(t)) == trim(symbol)) Then
        t_insert = t - 1
        Exit
      End If
    End Do

    If (t_insert < 0) Then
      Write (*, '(2a)') 'Error: element not found in POSCAR: ', trim(symbol)
      Stop
    End If

    types(n_atoms) = t_insert
    box_flat = (/ latvec(1,1), latvec(1,2), latvec(1,3), &
                  latvec(2,1), latvec(2,2), latvec(2,3), &
                  latvec(3,1), latvec(3,2), latvec(3,3) /)
    pos_flat = 0D0
    pos_flat(1:natoms_fw) = ipos(1, :)
    pos_flat(n_atoms+1:n_atoms+natoms_fw) = ipos(2, :)
    pos_flat(2*n_atoms+1:2*n_atoms+natoms_fw) = ipos(3, :)
    
    Deallocate(type_of_atom)
  End Subroutine prepare_insert_context

  Subroutine compute_total_energy_insert_ctx(ptr, latvec, n_atoms, types, box_flat, pos_flat, potential, force, virial, fpos, etot)
    Implicit None
    Type(c_ptr), Intent(In) :: ptr
    Real(Kind=8), Intent(In) :: latvec(3,3)
    Integer(Kind=c_int), Intent(In) :: n_atoms
    Integer(Kind=c_int), Intent(In) :: types(:)
    Real(Kind=c_double), Intent(In) :: box_flat(:)
    Real(Kind=c_double), Intent(InOut) :: pos_flat(:)
    Real(Kind=c_double), Intent(InOut) :: potential(:)
    Real(Kind=c_double), Intent(InOut) :: force(:)
    Real(Kind=c_double), Intent(InOut) :: virial(:)
    Real(Kind=8), Intent(In) :: fpos(:)               ! fractional [0,1)
    Real(Kind=8), Intent(Out) :: etot
    Real(Kind=8) :: r_cart(3)

    etot = 0D0

    r_cart = fpos(1)*latvec(:,1) + fpos(2)*latvec(:,2) + fpos(3)*latvec(:,3)
    pos_flat(n_atoms) = r_cart(1)
    pos_flat(2*n_atoms) = r_cart(2)
    pos_flat(3*n_atoms) = r_cart(3)
    Call nep_compute(ptr, n_atoms, types, box_flat, pos_flat, potential, force, virial)
    etot = Sum(potential)
  End Subroutine compute_total_energy_insert_ctx
  
  Subroutine calc_grid_energy(nxyz, fx, fy, fz, lat, elements, nat, cpos, symbol, egrid)    
    Implicit None
    Integer, Intent(In) :: nxyz(3)
    Real(Kind=8), Intent(In) :: fx(:), fy(:), fz(:)
    Real(Kind=8), Intent(In) :: lat(3,3)
    Character(Len=3), Intent(In) :: elements(:)
    Integer, Intent(In) :: nat(:)
    Real(Kind=8), Intent(In) :: cpos(:, :)       ! Cartesian Angstrom
    Character(Len=*), Intent(In) :: symbol
    Real(Kind=8), Intent(Out) :: egrid(:, :, :)
    Type(c_ptr) :: nep_ptr   
    Integer :: ix, iy, iz
    Real(Kind=8) :: f(3)
    Integer(Kind=c_int) :: n_atoms
    Integer(Kind=c_int), Allocatable :: types(:)
    Real(Kind=c_double), Allocatable :: box_flat(:)
    Real(Kind=c_double), Allocatable :: pos_flat(:)
    Real(Kind=c_double), Allocatable :: potential(:)
    Real(Kind=c_double), Allocatable :: force(:)
    Real(Kind=c_double), Allocatable :: virial(:)

    nep_ptr = c_null_ptr
    Call nep_init(nep_ptr)
    f = 0D0
    Call prepare_insert_context(lat, elements, nat, cpos, trim(symbol), n_atoms, types, box_flat, pos_flat, potential, force, virial)
    
    Do ix=1,nxyz(1)
      Do iy=1,nxyz(2)
        Do iz=1,nxyz(3)
          f(1) = fx(ix)
          f(2) = fy(iy)
          f(3) = fz(iz)
          If (f(1) >= 1D0) f(1) = f(1) - 1D0
          If (f(2) >= 1D0) f(2) = f(2) - 1D0
          If (f(3) >= 1D0) f(3) = f(3) - 1D0
    
          Call compute_total_energy_insert_ctx(nep_ptr, lat, n_atoms, types, box_flat, pos_flat, potential, force, virial, f, egrid(ix,iy,iz))

        End Do
      End Do
      Write(*, "(2(a,i0))") "    Progressing: ", ix, ' / ', nxyz(1)
    End Do
    Call nep_finalize(nep_ptr)
  End Subroutine calc_grid_energy
End Module nep_calc
