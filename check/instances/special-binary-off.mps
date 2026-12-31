NAME        
OBJSENSE
  MAX
ROWS
 N  Obj     
 G  r0      
 G  r1      
 L  r2      
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    c0        Obj       -1
    c0        r0        -4
    c0        r2        1.5
    c1        Obj       1
    c1        r0        -2
    c1        r2        -3
    c2        Obj       -1
    c2        r1        -4
    c2        r2        3.5
    MARK0001  'MARKER'                 'INTEND'
    c3        Obj       8
    c3        r0        -3.5
    c3        r1        -0.5
    c3        r2        1
    c4        Obj       5
    c4        r2        -1
    c5        Obj       -8
    c5        r0        4
    c5        r2        3
    c6        Obj       9
    c6        r0        1
    c6        r1        -2.5
RHS
    RHS_V     r0        -1
    RHS_V     r1        -4
    RHS_V     r2        -1
RANGES
    RANGE     r2        6
BOUNDS
 BV BOUND     c0      
 BV BOUND     c1      
 UI BOUND     c2        2
 UP BOUND     c3        2
 LO BOUND     c4        -2
 UP BOUND     c4        2
 UP BOUND     c5        1
 LO BOUND     c6        -3
 UP BOUND     c6        2
SOS
 S1 set0
    c0        700
    c1        101
    c2        102
    c3        203
    c5        505
    c6        206
 S2 set1
    c0        0
    c1        401
    c3        903
    c4        304
    c5        905
    c6        306
INDICATORS
 IF r2        c1        1
ENDATA
