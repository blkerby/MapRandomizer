;;; Full map viewer (third end-of-game stats screen)
;;;
;;; Screens: end screen -> stats 1 <-> stats 2 <-> map (L/R, wraps around).
;;; Select toggles the stars on the stats screens and does nothing on the map.
;;; D-pad scrolls. NMI and IRQ are off while the viewer runs, so it owns the PPU
;;; and the game's NMI puts registers, palettes and scrolls back afterwards.
;;; VRAM $0000-$3FFF is overwritten and not restored. The stats screens use
;;; $4000 and up; anything that needs the lower area must be reuploaded on exit.
;;; Nothing is written to SRAM.
;;;
;;; Explored tiles show the area color, all others a darker tint of it with
;;; gray walls and item dots (tinted tile copies).

arch snes.cpu
lorom

!viewer_code_start = $EAC820      ; must match stats_screens.asm
!viewer_code_end   = $EACF00

; Data written by map_tiles.rs (fn write_map_viewer_data), addresses must match
!viewer_start_x      = $EACF00    ; initial camera, pixels
!viewer_start_y      = $EACF02
!viewer_record_count = $EACF04
!viewer_offset_x     = $EACF06    ; 6 signed words: area origin on the combined grid, cells
!viewer_offset_y     = $EACF12
!viewer_ship_area    = $EACF1E    ; map area of Landing Site
!viewer_map          = $EACF20    ; compressed 72 x 72 words, palette bits = area
!viewer_records      = $EAE120    ; item byte, item mask, map offset, tile word

!update_stats_screen = $EAC170    ; asserted in stats_screens.asm
!stats_screen_var     = $7EF5A6   ; must match stats_screens.asm
!stats_palette_upload = $7EF5A8   ; must match stats_screens.asm
!reload_button_combo  = $82FE7E   ; must match fast_reload.asm / customize.rs

; WRAM
!map_buffer = $7F0000             ; $2880 bytes
!col_buffer = $7F2900             ; 64 words
!row_buffer = $7F2980             ; 64 words
!tile_used  = $7F2A00             ; $400 bytes, nonzero = slot keeps its graphics
!tile_remap = $7F2E00             ; 768 words, tile -> tinted copy slot, 0 = none
!exit_dir   = $7F3400             ; word: nonzero if the map was left with R, 0 for L

!map_cells      = 72
!cam_max_x      = 320             ; 72*8 - 256
!cam_max_y      = 352             ; 72*8 - 224
!scroll_speed   = 4               ; pixels per frame, must be 8 or less
!vram_tilemap   = $3000           ; 64x64 tilemap, tiles are at $0000-$2FFF
!blank_tile     = $001F
!gray_palette   = $1800           ; palette 6
!unexplored     = $2000           ; temporary mark in a map word (priority bit)
!tile_slots     = 768             ; tiles that fit below the tilemap
!map_bytes      = $2880           ; 72 * 72 words

; Direct page = stack frame
!cam_x       = $01
!cam_y       = $03
!win_x       = $05                ; first map column held in the VRAM tilemap
!win_y       = $07                ; first map row held in the VRAM tilemap
!pad_prev    = $09
!pad_cur     = $0B
!col_pending = $0D
!col_vaddr   = $0F
!row_pending = $11
!row_vaddr   = $13
!t0          = $15
!t1          = $17
!t2          = $19
!t3          = $1B
!t4          = $1D
!t5          = $1F
!t6          = $21
!next_slot   = $23
!frame_size  = $0030

org !viewer_code_start

; Replaces "jsl update_stats_screen" in stats_handler (called in forced blank when
; L or R was newly pressed, $8F). Order: stats 1 (var 1), stats 2 (var 0), map.
; update_stats_screen flips the screen variable, so this sets it to the opposite
; of the screen that should be shown, or leaves it alone for a plain flip.
map_viewer_select:
    php
    rep #$30
    lda.l !stats_palette_upload     ; set to 1 by stats_handler on the first press
    cmp.w #$0002
    bne .first                      ; first press: stats 1, no map
    lda.b $8F
    and.w #$0010
    bne .next                       ; R
    lda.l !stats_screen_var         ; L: previous screen
    bne .map                        ; from stats 1: wrap around to the map
    bra .done                       ; from stats 2: stats 1
.next:
    lda.l !stats_screen_var
    bne .done                       ; from stats 1: stats 2
.map:                               ; from stats 2 (R) or stats 1 (L)
    jsr map_viewer
    lda.l !exit_dir
    beq .back
    lda.w #$0000                    ; R: stats 1 (the flip makes the variable 1)
    bra .set
.back:
    lda.w #$0001                    ; L: stats 2 (the flip makes the variable 0)
.set:
    sta.l !stats_screen_var
    bra .done
.first:
    lda.w #$0002                    ; stats_handler only checks for nonzero
    sta.l !stats_palette_upload
    stz.w $00B3                     ; BG1/2/3 Y scroll: the credits scroll leaves these
    stz.w $00B7                     ; set until the next NMI, which would show the
    stz.w $00BB                     ; report shifted down for a moment
.done:
    plp
    jml !update_stats_screen        ; returns to stats_handler

map_viewer:
    php
    phb
    phd
    rep #$30
    phx
    phy
    pea $8080 : plb : plb           ; DB = $80: hardware registers and low WRAM
    tsc : sec : sbc.w #!frame_size : tcs : tcd

    sep #$20
    lda.b #$80 : sta.w $2100        ; forced blank
    stz.w $420C                     ; HDMA off
    lda.b #$01 : sta.w $4200        ; NMI and IRQ off, auto joypad read on

    jsr viewer_setup_ppu
    jsr viewer_load_palettes
    jsr viewer_load_tiles
    rep #$30
    jsr viewer_build_map
    jsr viewer_init_camera
    jsr viewer_fill_tilemap
    jsr viewer_loop

    sep #$20
    lda.b #$80 : sta.w $2100
    lda.w $4210                     ; clear any pending NMI flag
    lda.w $0085 : sta.w $420C       ; game's HDMA mirror
    lda.w $0084 : sta.w $4200       ; game's NMITIMEN mirror

    rep #$30
    tsc : clc : adc.w #!frame_size : tcs
    ply
    plx
    pld
    plb
    plp
    rts

viewer_setup_ppu:                   ; A 8-bit
    lda.b #$01 : sta.w $2105        ; mode 1, 8x8 tiles
    stz.w $2106                     ; mosaic off
    lda.b #(!vram_tilemap>>8)|$03 : sta.w $2107   ; BG1 tilemap, 64x64
    stz.w $210B                     ; BG1 tiles at $0000
    lda.b #$01 : sta.w $212C        ; BG1 only
    stz.w $212D
    stz.w $212E
    stz.w $212F
    stz.w $2123                     ; windows off
    stz.w $2124
    stz.w $2125
    stz.w $2130                     ; color math off
    stz.w $2131
    rts

; Palettes 0-5: pause palette 2 with each area's colors, plus darker copies of
; them in colors 9 and 10, and gray in color 11 (all used by unexplored tiles).
; Palette 6: gray, only shown if the tile slots for tinted copies run out.
; Base colors come from the ROM pause palette, as on the pause map.
viewer_load_palettes:               ; A 8-bit in and out
    stz.w $2121
    rep #$30
    ldy.w #$0000                    ; Y = area * 2
.area:
    ldx.w #$0000                    ; X = color * 2
.color:
    cpx.w #$0000 : beq .black
    cpx.w #$000A : beq .black       ; color 5, as load_map_screen does
    cpx.w #$0002 : beq .dark
    cpx.w #$0004 : beq .light
    cpx.w #$0006 : beq .white
    cpx.w #$0012 : beq .dim_dark    ; color 9
    cpx.w #$0014 : beq .dim_light   ; color 10
    cpx.w #$0016 : beq .dim_white   ; color 11
    lda.l $B6F040,x
    bra .write
.black:
    lda.w #$0000
    bra .write
.dark:
    phx
    tyx
    lda.l viewer_area_dark,x
    plx
    bra .write
.light:
    phx
    tyx
    lda.l viewer_area_light,x
    plx
    bra .write
.white:
    lda.w #$7FFF
    bra .write
.dim_white:
    lda.w #$3DEF                    ; half brightness white
    bra .write
.dim_dark:
    phx
    tyx
    lda.l viewer_area_dark,x
    plx
    bra .halve
.dim_light:
    phx
    tyx
    lda.l viewer_area_light,x
    plx
.halve:
    and.w #$7BDE : lsr              ; each of R, G, B divided by 2
.write:
    jsr viewer_write_color
    inx : inx
    cpx.w #$0020
    bne .color
    iny : iny
    cpy.w #$000C
    bne .area

    ldx.w #$0000                    ; palette 6 = pause palette 7
.gray:
    lda.l $B6F0E0,x
    jsr viewer_write_color
    inx : inx
    cpx.w #$0020
    bne .gray
    sep #$20
    rts

viewer_write_color:                ; A 16-bit = color
    sep #$20
    sta.w $2122
    xba
    sta.w $2122
    rep #$20
    rts

; must match area_palettes_explored(_light) in map_area.asm
viewer_area_dark:
    dw $6C12, $0240, $0017, $0230, $7583, $0195
viewer_area_light:
    dw $7DFB, $332C, $319F, $2EF7, $7E8C, $323D

viewer_load_tiles:                  ; A 8-bit
    lda.b #$80 : sta.w $2115
    ldx.w #$0000 : stx.w $2116
    ldx.w #$1801 : stx.w $4310
    ldx.w #$8000 : stx.w $4312
    lda.b #$E2   : sta.w $4314      ; map tiles at $E2:8000
    ldx.w #$6000 : stx.w $4315
    lda.b #$02   : sta.w $420B
    rts

; Copy the full map to WRAM, draw uncollected items and closed doors,
; then recolor the cells that were not explored. Needs forced blank.
viewer_build_map:                   ; A/X/Y 16-bit
    jsr viewer_unpack_map

    lda.l !viewer_record_count
    beq .color
    sta !t0
    ldx.w #$0000
.record:
    lda.l !viewer_records,x
    and.w #$00FF
    tay                             ; Y = item/door byte index
    phx
    tyx
    lda.l $7ED870,x
    plx
    sep #$20
    and.l !viewer_records+1,x
    rep #$20                        ; Z is kept
    bne .next_record                ; collected / opened
    lda.l !viewer_records+2,x
    tay
    lda.l !viewer_records+4,x
    phx
    tyx
    sta.l !map_buffer,x
    plx
.next_record:
    txa : clc : adc.w #$0006 : tax
    dec !t0
    bne .record

.color:
    jsr viewer_clear_tables
    ldx.w #$0000                    ; X = map offset
    stz !t1                         ; row
.row:
    stz !t0                         ; column
.cell:
    lda.l !map_buffer,x
    and.w #$03FF
    cmp.w #!blank_tile
    beq .next_cell
    jsr viewer_is_explored
    bcs .keep
    lda.l !map_buffer,x
    ora.w #!unexplored
    sta.l !map_buffer,x
    bra .next_cell
.keep:
    jsr viewer_mark_used            ; this tile's own graphics are on the map
.next_cell:
    inx : inx
    inc !t0
    lda !t0 : cmp.w #!map_cells : bne .cell
    inc !t1
    lda !t1 : cmp.w #!map_cells : bne .row
    jmp viewer_tint_unexplored

viewer_clear_tables:                ; A/X/Y 16-bit
    ldx.w #$09FE                    ; tile_used and tile_remap
    lda.w #$0000
.loop:
    sta.l !tile_used,x
    dex : dex
    bpl .loop
    sep #$20
    lda.b #$01 : sta.l !tile_used+!blank_tile
    rep #$20
    rts

viewer_mark_used:                   ; X = map offset, preserved
    phx
    lda.l !map_buffer,x
    and.w #$03FF
    tax
    sep #$20
    lda.b #$01 : sta.l !tile_used,x
    rep #$20
    plx
    rts

; Point unexplored cells at a tinted copy of their tile. Copies go into slots
; that no other cell needs. If the slots run out, the cell is shown gray.
viewer_tint_unexplored:             ; A/X/Y 16-bit
    lda.w #$0001 : sta !next_slot
    sep #$20
    lda.b #$80 : sta.w $2115        ; VRAM step 1 word
    rep #$20
    ldx.w #$0000                    ; X = map offset
.cell:
    lda.l !map_buffer,x
    bit.w #!unexplored
    beq .next
    and.w #$03FF
    asl
    sta !t0                         ; tile * 2
    phx
    tax
    lda.l !tile_remap,x
    bne .have
    jsr viewer_new_copy
.have:
    plx
    sta !t1                         ; copy slot, 0 = none
    cmp.w #$0000
    beq .no_room
    lda.l !map_buffer,x
    and.w #$DC00                    ; keep palette and flips
    ora !t1
    bra .store
.no_room:
    lda.l !map_buffer,x
    and.w #$C3FF
    ora.w #!gray_palette
.store:
    sta.l !map_buffer,x
.next:
    inx : inx
    cpx.w #!map_bytes
    bne .cell
    rts

; In: t0 = tile * 2. Out: A = slot holding the new copy, or 0 if none is free.
; Colors 1, 2, 3 become 9, 10, 11 (set bit plane 3). Color 13 (item dots)
; becomes 11 (set plane 1, clear plane 2). All other colors are unchanged.
viewer_new_copy:
    ldx !next_slot
.find:
    cpx.w #!tile_slots
    bcs .full
    lda.l !tile_used,x
    and.w #$00FF
    beq .found
    inx
    bra .find
.full:
    stx !next_slot
    lda.w #$0000
    rts

.found:
    stx !t1                         ; slot
    inx
    stx !next_slot
    ldx !t0
    lda !t1
    sta.l !tile_remap,x
    asl : asl : asl : asl
    sta.w $2116                     ; VRAM address = slot * 16
    lda !t0
    asl : asl : asl : asl
    tax                             ; X = tile * 32
    ldy.w #$0008
.planes01:
    lda.l $E28000,x : sta !t2       ; planes 0 and 1 of this row
    lda.l $E28000+16,x : sta !t3    ; planes 2 and 3
    jsr viewer_dot_mask
    xba                             ; into plane 1
    ora !t2
    sta.w $2118
    inx : inx
    dey
    bne .planes01
    ldy.w #$0008
.planes23:
    lda.l $E28000-16,x : sta !t2    ; planes 0 and 1 of this row
    lda.l $E28000,x : sta !t3       ; planes 2 and 3
    jsr viewer_dot_mask
    eor.w #$FFFF
    and !t3
    sta !t4                         ; planes 2/3 with color 13 removed from 2
    lda !t2
    xba
    ora !t2
    sta !t5                         ; low byte: pixel bit 0 OR bit 1
    lda !t3
    xba
    ora !t3                         ; low byte: pixel bit 2 OR bit 3
    eor.w #$FFFF
    and !t5                         ; pixels that are color 1, 2 or 3
    and.w #$00FF
    xba                             ; into plane 3
    ora !t4
    sta.w $2118
    inx : inx
    dey
    bne .planes23
    lda !t1
    rts

; In: t2 = planes 0/1, t3 = planes 2/3 of a tile row. Uses t4.
; Out: A = bit mask (low byte) of the pixels with color 13.
viewer_dot_mask:
    lda !t2
    xba
    eor.w #$FFFF
    and !t2                         ; low byte: bit 0 AND NOT bit 1
    sta !t4
    lda !t3
    xba
    and !t3                         ; low byte: bit 2 AND bit 3
    and !t4
    and.w #$00FF
    rts

; Unpack the map to WRAM with the game's routine at $80:B0FF (decompression.asm
; replaces it when fast decompression is on). It needs D = 0 and 16-bit A/X/Y.
viewer_unpack_map:                  ; A/X/Y 16-bit, DB = $80
    lda.w $0085 : pha               ; the fast version clears the HDMA mirror
    phd
    lda.w #$0000 : tcd
    lda.w #!viewer_map&$FFFF : sta.b $47    ; source
    sep #$20
    lda.b #!viewer_map>>16 : sta.b $49
    rep #$30
    jsl $80B0FF
    dl !map_buffer                  ; destination
    rep #$30
    pld
    pla : sta.w $0085
    rts

; In: X = map offset, t0 = column, t1 = row. Out: carry set if explored.
; Preserves X. Bit layout matches xy_to_explored_bit_ptr in patch.rs.
viewer_is_explored:
    phx
    lda.l !map_buffer,x
    and.w #$1C00
    xba
    lsr
    sta !t2                         ; area * 2
    tax

    lda !t1
    sec : sbc.l !viewer_offset_y,x
    inc
    asl : asl : asl : asl : asl
    sta !t3                         ; (local y + 1) * 32

    lda !t0
    sec : sbc.l !viewer_offset_x,x  ; local x
    cmp.w #$0020
    bcc .index
    clc : adc.w #$03E0              ; second page: + 32*32 - 32
.index:
    clc : adc !t3                   ; bit index within the area
    pha
    and.w #$0007
    tax
    lda.l viewer_bit_masks,x
    and.w #$00FF
    sta !t4                         ; mask
    pla
    lsr : lsr : lsr
    sta !t5                         ; byte within the area

    lda !t2
    xba
    lsr                             ; area * $100
    clc : adc !t5
    tax
    lda.l $7ECD52,x
    sta !t6

    lda !t2
    lsr
    ; The ending leaves $1F5B = $FFFF (stats.asm), but $07F7 still holds the
    ; ship's area, which may have newer explored bits than $7ECD52.
    cmp.l !viewer_ship_area
    bne .test
    ldx !t5
    lda.w $07F7,x
    ora !t6
    sta !t6
.test:
    lda !t6
    and !t4
    cmp.w #$0001                    ; carry set if nonzero
    plx
    rts

viewer_bit_masks:
    db $80, $40, $20, $10, $08, $04, $02, $01

viewer_init_camera:
    lda.l !viewer_start_x : sta !cam_x
    lsr : lsr : lsr
    cmp.w #$0008
    bcc .x_ok
    lda.w #$0008
.x_ok:
    sta !win_x
    lda.l !viewer_start_y : sta !cam_y
    lsr : lsr : lsr
    cmp.w #$0008
    bcc .y_ok
    lda.w #$0008
.y_ok:
    sta !win_y
    stz !col_pending
    stz !row_pending
    lda.w #$FFFF : sta !pad_prev    ; held buttons don't count until released
    rts

viewer_fill_tilemap:                ; forced blank
    lda.w #$0040 : sta !t6
    lda !win_y
.row:
    pha
    jsr viewer_build_row
    jsr viewer_upload_row
    pla
    inc
    dec !t6
    bne .row
    rts

; A = map row. Fills row_buffer with columns win_x .. win_x+63
viewer_build_row:
    sta !t0
    asl : asl : asl
    sta !t1                         ; row * 8
    asl : asl : asl                 ; row * 64
    clc : adc !t1                   ; row * 72
    clc : adc !win_x
    asl
    tax
    lda !win_x : sta !t1
    ldy.w #$0040
.cell:
    lda !t1
    and.w #$003F
    asl
    sta !t2
    lda.l !map_buffer,x
    phx
    ldx !t2
    sta.l !row_buffer,x
    plx
    inx : inx
    inc !t1
    dey
    bne .cell

    lda !t0
    and.w #$0020
    asl : asl : asl : asl : asl : asl   ; $0800 for rows 32-63
    sta !t1
    lda !t0
    and.w #$001F
    asl : asl : asl : asl : asl
    ora !t1
    clc : adc.w #!vram_tilemap
    sta !row_vaddr
    rts

; A = map column. Fills col_buffer with rows win_y .. win_y+63
viewer_build_col:
    sta !t0
    lda !win_y
    asl : asl : asl
    sta !t1
    asl : asl : asl
    clc : adc !t1                   ; win_y * 72
    clc : adc !t0
    asl
    tax
    lda !win_y : sta !t1
    ldy.w #$0040
.cell:
    lda !t1
    and.w #$003F
    asl
    sta !t2
    lda.l !map_buffer,x
    phx
    ldx !t2
    sta.l !col_buffer,x
    plx
    txa : clc : adc.w #!map_cells*2 : tax
    inc !t1
    dey
    bne .cell

    lda !t0
    and.w #$0020
    asl : asl : asl : asl : asl     ; $0400 for columns 32-63
    sta !t1
    lda !t0
    and.w #$001F
    ora !t1
    clc : adc.w #!vram_tilemap
    sta !col_vaddr
    rts

viewer_upload_row:                  ; vblank / forced blank only
    sep #$20
    lda.b #$80 : sta.w $2115        ; step 1 word
    lda.b #$7F : sta.w $4314
    rep #$20
    lda.w #$1801 : sta.w $4310
    ldx !row_vaddr
    lda.w #!row_buffer&$FFFF
    jsr viewer_dma_64
    lda !row_vaddr : clc : adc.w #$0400 : tax
    lda.w #(!row_buffer+$40)&$FFFF
    jmp viewer_dma_64

viewer_upload_col:                  ; vblank / forced blank only
    sep #$20
    lda.b #$81 : sta.w $2115        ; step 32 words
    lda.b #$7F : sta.w $4314
    rep #$20
    lda.w #$1801 : sta.w $4310
    ldx !col_vaddr
    lda.w #!col_buffer&$FFFF
    jsr viewer_dma_64
    lda !col_vaddr : clc : adc.w #$0800 : tax
    lda.w #(!col_buffer+$40)&$FFFF
    jmp viewer_dma_64

viewer_dma_64:                      ; A = source (bank $7F), X = VRAM word address
    stx.w $2116
    sta.w $4312
    lda.w #$0040 : sta.w $4315
    sep #$20
    lda.b #$02 : sta.w $420B
    rep #$20
    rts

; Runs until L or R is newly pressed, then sets exit_dir
viewer_loop:
.frame:
    sep #$20
.wait_active:
    lda.w $4212
    bmi .wait_active
.wait_vblank:
    lda.w $4212
    bpl .wait_vblank

    rep #$20
    lda !col_pending
    beq .no_col
    jsr viewer_upload_col
    stz !col_pending
.no_col:
    lda !row_pending
    beq .no_row
    jsr viewer_upload_row
    stz !row_pending
.no_row:
    sep #$20
    lda !cam_x   : sta.w $210D
    lda.b !cam_x+1 : sta.w $210D
    rep #$20
    lda !cam_y
    dec                             ; the first visible scanline is VOFS+1
    sep #$20
    sta.w $210E
    xba
    sta.w $210E
    lda.b #$0F : sta.w $2100

.wait_end:                          ; joypad auto read is finished by now
    lda.w $4212
    bmi .wait_end

    rep #$20
    lda.w $4218 : sta !pad_cur
    cmp.l !reload_button_combo      ; exact match, checked before L and R
    bne .no_reset
    jmp viewer_reset
.no_reset:
    lda !pad_prev
    eor.w #$FFFF
    and !pad_cur
    and.w #$0030                    ; L or R
    beq .move
    and.w #$0010                    ; R
    sta.l !exit_dir
    rts

.move:
    lda !pad_cur : sta !pad_prev

    lda !pad_cur
    and.w #$0200                    ; left
    beq .right
    lda !cam_x
    sec : sbc.w #!scroll_speed
    bpl .store_left
    lda.w #$0000
.store_left:
    sta !cam_x
.right:
    lda !pad_cur
    and.w #$0100
    beq .up
    lda !cam_x
    clc : adc.w #!scroll_speed
    cmp.w #!cam_max_x
    bcc .store_right
    lda.w #!cam_max_x
.store_right:
    sta !cam_x
.up:
    lda !pad_cur
    and.w #$0800
    beq .down
    lda !cam_y
    sec : sbc.w #!scroll_speed
    bpl .store_up
    lda.w #$0000
.store_up:
    sta !cam_y
.down:
    lda !pad_cur
    and.w #$0400
    beq .stream_x
    lda !cam_y
    clc : adc.w #!scroll_speed
    cmp.w #!cam_max_y
    bcc .store_down
    lda.w #!cam_max_y
.store_down:
    sta !cam_y

; The map (72) is bigger than the VRAM tilemap (64): load a new column / row
; when the view reaches the edge of what is loaded.
.stream_x:
    lda !cam_x
    lsr : lsr : lsr
    cmp !win_x
    bcs .check_right
    dec !win_x
    lda !win_x
    jsr viewer_build_col
    inc !col_pending
    bra .stream_y
.check_right:
    clc : adc.w #32                 ; last column on screen
    cmp.w #!map_cells
    bcc .right_ok
    lda.w #!map_cells-1
.right_ok:
    sec : sbc !win_x
    cmp.w #64
    bcc .stream_y
    lda !win_x : clc : adc.w #64
    jsr viewer_build_col
    inc !win_x
    inc !col_pending

.stream_y:
    lda !cam_y
    lsr : lsr : lsr
    cmp !win_y
    bcs .check_bottom
    dec !win_y
    lda !win_y
    jsr viewer_build_row
    inc !row_pending
    jmp .frame
.check_bottom:
    clc : adc.w #28                 ; last row on screen
    cmp.w #!map_cells
    bcc .bottom_ok
    lda.w #!map_cells-1
.bottom_ok:
    sec : sbc !win_y
    cmp.w #64
    bcc .next_frame
    lda !win_y : clc : adc.w #64
    jsr viewer_build_row
    inc !win_y
    inc !row_pending
.next_frame:
    jmp .frame

; Same steps as the ending reset in fast_reload.asm (.reset), keep them in step.
; Never returns.
viewer_reset:
    sep #$20
    lda.b #$80 : sta.w $2100        ; screen stays black
    lda.w $4210                     ; clear any pending NMI flag
    lda.w $0085 : sta.w $420C       ; game's HDMA mirror
    lda.w $0084 : sta.w $4200       ; game's NMITIMEN mirror

    rep #$30
    lda.w #$0000 : tcd              ; direct page back to $0000
    stz.w $2006                     ; stop MSU
    stz.w $2007
    stz.b $00                       ; stop music
    stz.b $02
    jsl $808024
    jml $80841C                     ; reboot

print "Map viewer code ends at: $", pc
assert pc() <= !viewer_code_end
