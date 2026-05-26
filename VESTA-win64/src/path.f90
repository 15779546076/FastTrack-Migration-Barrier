! Function: Energy minimum search and minimax path (periodic) via minimax Dijkstra
Module path
  Implicit None
  Private
  Public :: find_global_min, bottleneck_barrier_pbc

Contains
  Subroutine find_global_min(energy, nxyz, imin, jmin, kmin, emin)
    Implicit None
    Real(Kind=8), Intent(In) :: energy(:, :, :)
    Integer, Intent(In) :: nxyz(3)
    Integer, Intent(Out) :: imin, jmin, kmin
    Real(Kind=8), Intent(Out) :: emin
    Integer :: ix, iy, iz
    emin = huge(1D0)
    imin = 1; jmin = 1; kmin = 1
    Do iz=1,nxyz(3)
      Do iy=1,nxyz(2)
        Do ix=1,nxyz(1)
          If (energy(ix,iy,iz) < emin) Then
            emin = energy(ix,iy,iz)
            imin = ix
            jmin = iy 
            kmin = iz
          End If
        End Do
      End Do
    End Do
  End Subroutine find_global_min

  Subroutine bottleneck_barrier_pbc(energy, nxyz, src, path_len, path_idx, e_sad, e_min)
    Implicit None
    Real(Kind=8), Intent(In) :: energy(:, :, :)
    Integer, Intent(In) :: nxyz(3)
    Integer, Intent(In) :: src(:)
    Integer, Intent(Out) :: path_len
    Integer, Allocatable, Intent(Out) :: path_idx(:,:)
    Real(Kind=8), Intent(Out) :: e_sad, e_min
    Integer :: n, src_id, u, v, best_id
    Real(Kind=8), Allocatable :: dist(:)
    Integer, Allocatable :: parent(:)
    Logical, Allocatable :: visited(:)
    Integer, Allocatable :: heap(:), hpos(:)
    Integer :: hsize
    Integer :: ix, iy, iz, nx1, ny1, nz1, step
    Real(Kind=8) :: nd
    Integer :: ierr

    path_len = 0
    e_sad = 0D0
    e_min = 0D0

    If (Size(src) < 3) Then
      Return
    End If

    If (Size(energy,1) < nxyz(1) .Or. Size(energy,2) < nxyz(2) .Or. Size(energy,3) < nxyz(3)) Then
      Return
    End If

    e_min = energy(src(1),src(2),src(3))
    n = nxyz(1)*nxyz(2)*nxyz(3)

    Allocate(dist(n), Stat=ierr)
    If (ierr /= 0) Return

    dist = huge(1D0)
    Allocate(parent(n), Stat=ierr)
    If (ierr /= 0) Then
      If (Allocated(dist)) Deallocate(dist)
      Return
    End If
    parent = 0
    Allocate(visited(n), Stat=ierr)
    If (ierr /= 0) Then
      If (Allocated(dist)) Deallocate(dist)
      If (Allocated(parent)) Deallocate(parent)
      Return
    End If
    visited = .False.
    Allocate(heap(n), Stat=ierr)
    If (ierr /= 0) Then
      If (Allocated(dist)) Deallocate(dist)
      If (Allocated(parent)) Deallocate(parent)
      If (Allocated(visited)) Deallocate(visited)
      Return
    End If
    heap = 0
    Allocate(hpos(n), Stat=ierr)
    If (ierr /= 0) Then
      If (Allocated(dist)) Deallocate(dist)
      If (Allocated(parent)) Deallocate(parent)
      If (Allocated(visited)) Deallocate(visited)
      If (Allocated(heap)) Deallocate(heap)
      Return
    End If
    hpos = 0
    hsize = 0
    src_id = flatten_id(src(1), src(2), src(3), nxyz(1), nxyz(2))
    dist(src_id) = e_min
    Call heap_push_or_decrease(src_id, dist, heap, hpos, hsize)
    best_id = 0
    Do While (hsize > 0)
      u = heap_popmin(dist, heap, hpos, hsize)
      If (u <= 0) Exit
      If (visited(u)) Cycle
      visited(u) = .True.
      Call unflatten_id(u, nxyz(1), nxyz(2), ix, iy, iz)
      If ((u /= src_id) .And. (ix==1 .Or. ix==nxyz(1) .Or. iy==1 .Or. iy==nxyz(2) .Or. iz==1 .Or. iz==nxyz(3))) Then
        best_id = u
        Exit
      End If
      Do step=1,6
        nx1 = ix; ny1 = iy; nz1 = iz
        Select Case(step)
        Case(1); nx1 = ix + 1
        Case(2); nx1 = ix - 1
        Case(3); ny1 = iy + 1
        Case(4); ny1 = iy - 1
        Case(5); nz1 = iz + 1
        Case(6); nz1 = iz - 1
        End Select
        If (nx1 < 1 .Or. nx1 > nxyz(1)) Cycle
        If (ny1 < 1 .Or. ny1 > nxyz(2)) Cycle
        If (nz1 < 1 .Or. nz1 > nxyz(3)) Cycle
        v = flatten_id(nx1, ny1, nz1, nxyz(1), nxyz(2))
        If (visited(v)) Cycle
        nd = max(dist(u), energy(nx1,ny1,nz1))
        If (nd < dist(v)) Then
          dist(v) = nd
          parent(v) = u
          Call heap_push_or_decrease(v, dist, heap, hpos, hsize)
        End If
      End Do
    End Do

    If (best_id == 0) Then
      path_len = 1
      Allocate(path_idx(3,1), Stat=ierr)
      If (ierr /= 0) Then
        path_len = 0
        If (Allocated(dist)) Deallocate(dist)
        If (Allocated(parent)) Deallocate(parent)
        If (Allocated(visited)) Deallocate(visited)
        If (Allocated(heap)) Deallocate(heap)
        If (Allocated(hpos)) Deallocate(hpos)
        Return
      End If
      path_idx(:,1) = src
      e_sad = e_min
      If (Allocated(dist)) Deallocate(dist)
      If (Allocated(parent)) Deallocate(parent)
      If (Allocated(visited)) Deallocate(visited)
      If (Allocated(heap)) Deallocate(heap)
      If (Allocated(hpos)) Deallocate(hpos)
      Return
    End If

    e_sad = dist(best_id)
    path_len = 0
    u = best_id
    
    Do While (u /= 0)
      path_len = path_len + 1
      u = parent(u)
    End Do
    
    Allocate(path_idx(3, path_len), Stat=ierr)
    If (ierr /= 0) Then
      path_len = 0
      If (Allocated(dist)) Deallocate(dist)
      If (Allocated(parent)) Deallocate(parent)
      If (Allocated(visited)) Deallocate(visited)
      If (Allocated(heap)) Deallocate(heap)
      If (Allocated(hpos)) Deallocate(hpos)
      Return
    End If
    u = best_id
    Do step=path_len,1,-1
      Call unflatten_id(u, nxyz(1), nxyz(2), ix, iy, iz)
      path_idx(1,step) = ix
      path_idx(2,step) = iy
      path_idx(3,step) = iz
      u = parent(u)
    End Do
    If (Allocated(dist)) Deallocate(dist)
    If (Allocated(parent)) Deallocate(parent)
    If (Allocated(visited)) Deallocate(visited)
    If (Allocated(heap)) Deallocate(heap)
    If (Allocated(hpos)) Deallocate(hpos)
  End Subroutine bottleneck_barrier_pbc

  Pure Integer Function flatten_id(ix, iy, iz, nx, ny) Result(idf)
    Implicit None
    Integer, Intent(In) :: ix, iy, iz, nx, ny
    idf = (iz-1)*nx*ny + (iy-1)*nx + ix
  End Function flatten_id

  Pure Subroutine unflatten_id(idu, nx, ny, ix, iy, iz)
    Implicit None
    Integer, Intent(In) :: idu, nx, ny
    Integer, Intent(Out) :: ix, iy, iz
    Integer :: t
    t = idu - 1
    iz = t/(nx*ny) + 1
    t = t - (iz-1)*nx*ny
    iy = t/nx + 1
    ix = t - (iy-1)*nx + 1
  End Subroutine unflatten_id

  Subroutine heap_push_or_decrease(node, dist, heap, hpos, hsize)
    Implicit None
    Integer, Intent(In) :: node
    Real(Kind=8), Intent(In) :: dist(:)
    Integer, Intent(InOut) :: heap(:), hpos(:)
    Integer, Intent(InOut) :: hsize
    Integer :: i
    If (hpos(node) == 0) Then
      hsize = hsize + 1
      heap(hsize) = node
      hpos(node) = hsize
      Call heap_sift_up(hsize, dist, heap, hpos)
    Else
      i = hpos(node)
      Call heap_sift_up(i, dist, heap, hpos)
    End If
  End Subroutine heap_push_or_decrease

  Integer Function heap_popmin(dist, heap, hpos, hsize) Result(node)
    Implicit None
    Real(Kind=8), Intent(In) :: dist(:)
    Integer, Intent(InOut) :: heap(:), hpos(:)
    Integer, Intent(InOut) :: hsize
    Integer :: top
    If (hsize <= 0) Then
      node = 0
      Return
    End If
    top = heap(1)
    heap(1) = heap(hsize)
    hpos(heap(1)) = 1
    heap(hsize) = 0
    hpos(top) = 0
    hsize = hsize - 1
    If (hsize > 0) Then
      Call heap_sift_down(1, dist, heap, hpos, hsize)
    End If
    node = top
  End Function heap_popmin

  Subroutine heap_sift_up(i, dist, heap, hpos)
    Implicit None
    Integer, Intent(In) :: i
    Real(Kind=8), Intent(In) :: dist(:)
    Integer, Intent(InOut) :: heap(:), hpos(:)
    Integer :: k, p, tmp
    k = i
    Do While (k > 1)
      p = k/2
      If (dist(heap(p)) <= dist(heap(k))) Exit
      tmp = heap(p)
      heap(p) = heap(k)
      heap(k) = tmp
      hpos(heap(p)) = p
      hpos(heap(k)) = k
      k = p
    End Do
  End Subroutine heap_sift_up

  Subroutine heap_sift_down(i, dist, heap, hpos, hsize)
    Implicit None
    Integer, Intent(In) :: i, hsize
    Real(Kind=8), Intent(In) :: dist(:)
    Integer, Intent(InOut) :: heap(:), hpos(:)
    Integer :: k, l, r, m, tmp
    k = i
    Do While(.true.)
      l = 2*k
      r = l + 1
      m = k
      If (l <= hsize) Then
        If (dist(heap(l)) < dist(heap(m))) m = l
      End If
      If (r <= hsize) Then
        If (dist(heap(r)) < dist(heap(m))) m = r
      End If
      If (m == k) Exit
      tmp = heap(k)
      heap(k) = heap(m)
      heap(m) = tmp
      hpos(heap(k)) = k
      hpos(heap(m)) = m
      k = m
    End Do
  End Subroutine heap_sift_down
End Module path
