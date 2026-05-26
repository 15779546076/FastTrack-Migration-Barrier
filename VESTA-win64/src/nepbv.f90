Program nepbv
  Use grid, Only: build_grid
  Use nep_calc, Only: calc_grid_energy
  Use output, Only: write_grd
  Use path, Only: bottleneck_barrier_pbc, find_global_min
  Use readinp, Only: readinputs, readpos, remove_element_by_symbol

  Implicit None

  Character(Len=16) :: symbol
  Real(Kind=8) :: step
  Real(Kind=8) :: lat(3, 3)
  Real(Kind=8) :: e_min, e_sad
  Real(Kind=8), Allocatable :: pos(:, :)
  Character(Len=3), Allocatable :: elements(:)
  Integer, Allocatable :: nat(:)
  Integer :: nxyz(3)
  Real(Kind=8), Allocatable :: fx(:), fy(:), fz(:)
  Real(Kind=8), Allocatable :: egrid(:, :, :)

  Integer :: imin, jmin, kmin
  Integer :: path_len
  Integer, Allocatable :: path_idx(:,:)

! Variables for timing the program execution
  Integer (Kind=4) :: time_begin, time_end, time_rate
  Real (Kind=8) :: time_last
  
! Start timing and print program header
  Call system_clock(time_begin, time_rate)
  Call print_header()

  Write (*, '(a)') '================================================================'
  Write (*, '(a)') "Reading inputs......"
  Call readinputs(symbol, step)
  Write (*, '(a)')
  
  Write (*, '(a)') '================================================================'  
  Write (*, '(a)') "Reading poscar......"
  Call readpos(lat, elements, nat, pos)
  Write (*, '(a)')

  Write (*, '(a)') '================================================================'
  Write(*,"(2a)") "Removing element: ", symbol
  Call remove_element_by_symbol(trim(symbol), elements, nat, pos)
  Write (*, '(a)')

  Write (*, '(a)') '================================================================'
  Write (*, '(a)') "Building grid......"     
  Call build_grid(lat, step, nxyz, fx, fy, fz)
  Write (*, '(a)')

  Allocate(egrid(nxyz(1),nxyz(2),nxyz(3)))
  egrid = 0D0

  Write (*, '(a)') '================================================================'
  Write (*, '(a)') "Calculating energy......"
  Call calc_grid_energy(nxyz, fx, fy, fz, lat, elements, nat, pos, trim(symbol), egrid)
  Write (*, '(a)')
  
  Write (*, '(a)') '================================================================'
  Write (*, '(a)') "Dumping energy......"
  Call write_grd(lat, nxyz, egrid)
  Write (*, '(a)')
  
  Write (*, '(a)') '================================================================'
  Write (*, '(a)') "Calculating global min......"
  Call find_global_min(egrid, nxyz, imin, jmin, kmin, e_min)
  Write (*, '(a,es20.13)') '    E_min: ', e_min
  Write (*, '(a)')
  
  Write (*, '(a)') '================================================================'
  Write (*, '(a)') "Calculating barrier......"
  Call bottleneck_barrier_pbc(egrid, nxyz, (/imin, jmin, kmin/), path_len, path_idx, e_sad, e_min)
  Write (*, '(a,es20.13)') '    E_saddle (minimax): ', e_sad
  Write (*, '(a,es20.13)') '               Barrier: ', e_sad - e_min
  If (Allocated(path_idx)) Deallocate(path_idx)

! Calculate and display total execution time
  Call system_clock(time_end)
  If (time_rate>0) Then
    time_last = real(time_end-time_begin, kind=8)/real(time_rate, kind=8)
  Else
    time_last = 0.D0
  End If

  Write (*, '(a,f0.2,a)') 'The program lasts ', time_last, ' seconds.'
  Write (*, '(a)')
  Call print_header
Contains
!===========================================================================
! Print program header with version and feature information
!===========================================================================
  Subroutine print_header()
    Implicit None
    Write (*, '(a)') '================================================================'
    Write (*, '(a)') '        NEPBVSE: A Fast BVSE Calculator                         '
    Write (*, '(a)') '         Version 1.0 (Fortran Rewrite)                          '
    Write (*, '(a)') '================================================================'
    Write (*, '(a)')
    Write (*, '(a)')
  End Subroutine print_header
End Program nepbv
