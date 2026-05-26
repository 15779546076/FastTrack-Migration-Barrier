Module readinp
  Implicit None
  Private
  Public :: readinputs, readpos, remove_element_by_symbol

Contains
  Subroutine readinputs(symbol, step)
    Implicit None
    Character(Len=*), Intent(Out) :: symbol
    Real(Kind=8), Intent(Out) :: step

    Integer :: nargs, istat
    Character(Len=16) :: step_arg
    Logical :: has_poscar, has_nep

    symbol = ' '
    step = 0.1D0

    nargs = command_argument_count()
    If (nargs < 1) Then
      Call print_help()
      Stop
    End If

    Call get_command_argument(1, symbol)
    If (trim(symbol) == '-h' .Or. trim(symbol) == '--help' .Or. trim(symbol) == 'help') Then
      Call print_help()
      Stop
    End If

    If (nargs >= 2) Then
      Call get_command_argument(2, step_arg)
      Read(step_arg, *, Iostat=istat) step
      If (istat /= 0) step = 0.1D0
    End If

    Inquire(File='POSCAR', Exist=has_poscar)
    Inquire(File='nep.txt', Exist=has_nep)
    If (.Not. has_poscar) Then
      Write(*, *) "No POSCAR!"
      Stop
    End If

    If (.Not. has_nep) Then
      Write(*, *) "No nep.txt!"
      Stop
    End If

    Write(*,'(2a)') "    Ionic atomic symbol: ", symbol
    Write(*,'(a,f0.2)') "          R-spacing (A): ", step
  End Subroutine readinputs

  Subroutine readpos(latvec, syms, nats, cpos)
    Implicit None
    Real(Kind=8), Intent(Out) :: latvec(3, 3)
    Character(Len=3), Allocatable, Intent(Out) :: syms(:)
    Integer, Allocatable, Intent(Out) :: nats(:)
    Real(Kind=8), Allocatable, Intent(Out) :: cpos(:, :)  ! 3 x natoms (Cartesian Angstrom)
    !
    Character(Len=256) :: line, elements_line, counts_line
    Integer :: i, ntypes, istat
    Real(Kind=8) :: lscale
    Logical :: is_direct
    Integer, Parameter :: max_types = 64
    Integer :: type_counts(max_types)

    Open(Unit=1001, File="POSCAR", Status='old', Action='read')
    Read(1001,'(A)') line ! Comment
    Read(1001,*) lscale
    Read(1001,*) latvec(:,1)
    Read(1001,*) latvec(:,2)
    Read(1001,*) latvec(:,3)

    latvec = lscale*latvec
    
    Read(1001,'(A)') elements_line
    elements_line = adjustl(elements_line)
    If (Len_Trim(elements_line) == 0) Then
      Write(*,*) "Error: invalid POSCAR (missing element symbols line)."
      Stop
    End If
    If (.Not. ((elements_line(1:1) >= 'A' .and. elements_line(1:1) <= 'Z') .or. &
               (elements_line(1:1) >= 'a' .and. elements_line(1:1) <= 'z'))) Then
      Write(*,*) "Error: only support VASP 5.x POSCAR format."
      Stop
    End If

    Read(1001,'(A)') counts_line
    type_counts = 0
    Read(counts_line, *, Iostat=istat) type_counts
    If (istat > 0) Then
      Write(*,*) "Error: invalid POSCAR (failed to parse atom counts)."
      Stop
    End If

    ntypes = 0
    Do i = 1, max_types
      If (type_counts(i) > 0) Then
        ntypes = ntypes + 1
      Else
        Exit
      End If
    End Do
    If (ntypes <= 0) Then
      Write(*,*) "Error: invalid POSCAR (no atom types found)."
      Stop
    End If

    Allocate(syms(ntypes))
    Allocate(nats(ntypes))

    Read(elements_line, *, Iostat=istat) syms(:)
    If (istat > 0) Then
      Write(*,*) "Error: invalid POSCAR (failed to parse element symbols)."
      Stop
    End If
    Read(counts_line, *, Iostat=istat) nats(:)
    If (istat > 0) Then
      Write(*,*) "Error: invalid POSCAR (failed to parse atom counts)."
      Stop
    End If

    Read(1001,'(A)') line
    Write(*,'(a,i0)')         "    No. of atomic type: ", ntypes
    Write(*,'(100a)')         "        Atomic symbols: ", syms(:)    
    Write(*,'(a,100(i0,1x))') "          No. of atoms: ", nats(:)

    line = adjustl(line)
    If (Len_Trim(line) > 0 .And. (line(1:1) == 'S' .Or. line(1:1) == 's')) Then
      Write(*,'(a)') "Selective dynamics mode!"
      Read(1001,'(A)') line
      line = adjustl(line)
    End If
    
    is_direct = (Len_Trim(line) > 0 .And. (line(1:1) == 'D' .Or. line(1:1) == 'd'))
    Allocate(cpos(3, sum(nats)))
    
    Do i = 1, sum(nats)
      Read(1001, *) cpos(:, i)
      If(is_direct) Then
        cpos(:,i) = cpos(1,i)*latvec(:,1) + cpos(2,i)*latvec(:,2) + cpos(3,i)*latvec(:,3)
      End If
    End Do
    Close(1001)
  End Subroutine readpos

  Subroutine remove_element_by_symbol(symbol, elements, nat, positions)
    Implicit None
    Character(Len=*), Intent(In) :: symbol
    Character(Len=3), Intent(In) :: elements(:)
    Integer, Intent(InOut) :: nat(:)
    Real(Kind=8), Intent(InOut), Allocatable :: positions(:, :)
    Integer :: natoms, t, keep_n
    Integer :: start_idx, end_idx
    Integer :: out_start, out_end
    Integer :: tgt_type
    Real(Kind=8), Allocatable :: newpos(:, :)
    Integer :: ierr
    natoms = Size(positions,2)
    tgt_type = -1
    Do t=1,Size(elements)
      If (trim(elements(t)) == trim(symbol)) Then
        tgt_type = t
        Exit
      End If
    End Do
    If (tgt_type < 0) Then
      Return
    End If
    keep_n = natoms - nat(tgt_type)
    If (keep_n <= 0) Then
      If (Allocated(positions)) Deallocate(positions)
      nat(tgt_type) = 0
      Return
    End If

    Allocate(newpos(3, keep_n), Stat=ierr)
    If (ierr /= 0) Return

    out_start = 1
    start_idx = 1
    Do t=1,Size(nat)
      end_idx = start_idx + nat(t) - 1
      If (nat(t) > 0 .And. t /= tgt_type) Then
        out_end = out_start + nat(t) - 1
        newpos(:, out_start:out_end) = positions(:, start_idx:end_idx)
        out_start = out_end + 1
      End If
      start_idx = end_idx + 1
    End Do

    Call move_alloc(newpos, positions)
    nat(tgt_type) = 0
  End Subroutine remove_element_by_symbol

  Subroutine print_help()
    Implicit None
    Write(*,'(a)') 'Usage:'
    Write(*,'(a)') '  nepbv -h | --help | help'
    Write(*,'(a)') '  nepbv <symbol> [step_Angstrom]'
    Write(*,'(a)')
    Write(*,'(a)') 'Inputs (current directory):'
    Write(*,'(a)') '  POSCAR   (VASP 5.x)'
    Write(*,'(a)') '  nep.txt  (NEP model)'
    Write(*,'(a)')
    Write(*,'(a)') 'Arguments:'
    Write(*,'(a)') '  symbol          mobile ion element symbol to remove/insert, e.g. Li'
    Write(*,'(a)') '  step_Angstrom   grid step in Angstrom, default 0.1'
    Write(*,'(a)')
    Write(*,'(a)') 'Outputs:'
    Write(*,'(a)') '  nepBVSE.grd     VESTA .grd volumetric field (bvlain-compatible)'
  End Subroutine print_help
End Module readinp
