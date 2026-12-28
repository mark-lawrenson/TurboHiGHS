! Solves small.mps through the Fortran binding. Usage: small FILE THREADS
program small
  use, intrinsic :: iso_c_binding
  use highs_fortran_api
  implicit none
  type ( c_ptr ) :: h
  character ( len=4096 ) :: file, word
  integer ( c_int ) :: threads
  integer :: status
  real ( c_double ) :: objective

  call get_command_argument( 1, file )
  call get_command_argument( 2, word )
  read ( word, * ) threads
  h = Highs_create()
  status = Highs_setBoolOptionValue( h, "output_flag"//C_NULL_CHAR, logical( .false., c_bool ) )
  if ( status /= 0 ) stop 1
  status = Highs_setStringOptionValue( h, "presolve"//C_NULL_CHAR, "off"//C_NULL_CHAR )
  if ( status /= 0 ) stop 1
  status = Highs_setIntOptionValue( h, "threads"//C_NULL_CHAR, threads )
  if ( status /= 0 ) stop 1
  status = Highs_readModel( h, trim( file )//C_NULL_CHAR )
  if ( status /= 0 ) stop 1
  status = Highs_run( h )
  if ( status /= 0 ) stop 1
  if ( Highs_getModelStatus( h ) /= 7 ) stop 1
  objective = Highs_getObjectiveValue( h )
  call Highs_destroy( h )
  print '(a,f0.6)', 'objective=', objective
  if ( abs( objective - 65 ) > 1d-6 ) stop 1
end program small
