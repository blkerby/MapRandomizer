;; Animated pause map markers and activated map stations
;; nn_357

lorom
arch 65816

!bank_df_free_space_start = $dfe212 ; this location must match fn write_double_item_table in map_tiles.rs
!bank_df_free_space_end = $dfe3c2

!interval = #$001B
!current_area = $7e1f5b    
!animate_mask = $7ef5a0
!tile_timer = $7ef5a2      
!tile_state = $7ef5a4

;;; Vanilla hooks

org $82913B     ;;; $9120: Pause menu - index 0: map screen ;;;
    jsl AnimateTile
    nop
    nop                    

org $82941e     ;;; ;;; $93C3: Load pause menu map tilemap and area label ;;;
    jsl BuildAnimateBitMask
    nop 
    nop 
    nop 
    nop
    
    
;;; Custom code

org !bank_df_free_space_start

; the contents of this table is modified by fn write_double_item_table in map_tiles.rs
;
; +0	area index [table is generated in area order of the rooms]
;	+2	VRAM tilemap dest
;	+4	tile_a, the priority tile, revealed (palette 7). $FFFF if both items are the same type, so it never matches and tries to flip a tile to an identical tile
;	+6	tile_b, the other item’s tile, revealed (palette 7)
;	+8	byte offset of tile_b’s item in the collected-items array at $7ED870
;	+10	bit mask for tile_b’s item within that byte
;	+12	tile_a for visited tiles (palette 2). $FFFF if same type
;	+14	tile_b for visited tiles (palette 2)

; Padding: unused entries are $FFFF, $0000, $FFFF, $0000, $0000, $0000, $FFFF, $0000.

DoubleItemTable: 
  dw $0000, $0000, $0000, $0000, $0000, $0000, $0000, $0000 ; Billy Mays
  dw $0000, $0000, $0000, $0000, $0000, $0000, $0000, $0000 ; West Sand Pit
  dw $0000, $0000, $0000, $0000, $0000, $0000, $0000, $0000 ; Watering Hole
  dw $0000, $0000, $0000, $0000, $0000, $0000, $0000, $0000 ; Green Pirates Shaft
  dw $0000, $0000, $0000, $0000, $0000, $0000, $0000, $0000 ; Green Brinstar Reserve
  dw $0000, $0000, $0000, $0000, $0000, $0000, $0000, $0000 ; Norfair Reserve
  dw $0000, $0000, $0000, $0000, $0000, $0000, $0000, $0000 ; Bomb Torizo (when it's an objective)
DoubleItemTableEnd:

; Mask layout: !animate_mask uses bit n for “animate entry n” and bit n+8 for “entry n is visited” (VisitedRowMasks).

RowBitMasks:
  dw $0001, $0002, $0004, $0008, $0010, $0020, $0040

VisitedRowMasks:
  dw $0101, $0202, $0404, $0808, $1010, $2020, $4040
    
BuildAnimateBitMask:

  phb
  php
  rep #$30
  pha
  phx
  phy
  phk
  plb

  lda #$0015             ; first pause map change after six ticks
  sta !tile_timer
  lda #$0000
  sta !tile_state
  sta !animate_mask

  ldy #$0000

.loop
  lda.w DoubleItemTable,y
  cmp !current_area
  bne .next_entry

  lda.w DoubleItemTable+8,y
  tax
  lda $7ed870,x
  and.w DoubleItemTable+10,y
  bne .next_entry

  lda.w DoubleItemTable+2,y
  sec
  sbc #$3000
  asl
  tax
  lda $7e4000,x
  cmp.w DoubleItemTable+4,y
  beq .revealed
  cmp.w DoubleItemTable+12,y
  bne .next_entry

  tya
  lsr
  lsr
  lsr
  tax
  lda.w VisitedRowMasks,x
  bra .set_mask

.revealed
  tya
  lsr
  lsr
  lsr
  tax
  lda.w RowBitMasks,x

.set_mask
  ora !animate_mask
  sta !animate_mask

.next_entry
  tya
  clc
  adc #$0010
  tay
  cpy #DoubleItemTableEnd-DoubleItemTable
  bne .loop

  ply
  plx
  pla
  plp
  plb
  cmp #$0007  ;
  bmi .skip   ; hijacked code. (dont' think this does anything in MapRando anyway, it's for Debug options but restore it regardless.)
  lda #$0000  ;
.skip
  rtl
  

AnimateTile:
  php
  rep #$30
  lda !tile_timer
  inc
  cmp !interval
  bcs .run
  sta !tile_timer
  brl .return
.run
  phx
  phy
  phb
  phk
  plb

  lda #$0000
  sta !tile_timer
  lda !tile_state
  eor #$0002              ; byte offset of tile_a / tile_b
  sta !tile_state

  ; Stations share the item animation timer, but !animate_mask only covers
  ; DoubleItemTable. Check the station even when no item markers animate.
  jsr AnimateMapStation
  lda !animate_mask
  beq .done
  pha                     ; running copy of the mask, shifted once per entry

  ldy #$0000              ; table offset
  lda.l $7e0330
  tax

.loop
  lda $01,s
  lsr
  sta $01,s
  bcc .next               ; bit not set

  lda DoubleItemTable,y
  cmp !current_area
  bne .next

  lda #$0002
  sta $7e00d0,x           ; size
  lda $01,s
  and #$0080
  lsr
  lsr
  lsr
  lsr
  clc
  adc !tile_state
  sta $7e00d2,x
  tya
  clc
  adc #DoubleItemTable+4
  adc $7e00d2,x
  sta $7e00d2,x           ; source = tile_a or tile_b, revealed or visited
  lda #$00df
  sta $7e00d4,x           ; bank (dest write below overwrites the stray high byte)
  lda DoubleItemTable+2,y
  sta $7e00d5,x           ; VRAM dest
  txa
  clc
  adc #$0007
  tax

.next
  tya
  clc
  adc #$0010
  tay
  cpy #DoubleItemTableEnd-DoubleItemTable
  bne .loop

  txa
  sta.l $7e0330
  pla

.done
  plb
  ply
  plx
.return
  plp
  lda #$0000 
  sta $0763   
  rtl
  
assert pc() <= !bank_df_free_space_end

org $DFF5A0
; write_station_animations in map_tiles.rs fills one entry per randomized area.
; +0, +2: tilemap words for the two frames, including the visited palette.
; +4: VRAM word address on the pause map, or zero if animation is disabled.
; The game reuses the $7E4000 tilemap buffer after loading the map, so we
; copy the complete word from ROM on each tick.
StationTable:
  fillbyte $00
  fill 6*6

AnimateMapStation:
  ; Use the area being viewed, which can differ from Samus's current area.
  lda !current_area
  tax
  lda.l $7ED908,x         ; area map collected
  and #$00FF
  beq .done
  txa
  asl
  clc
  adc !current_area
  asl
  tay                     ; Y = (2 * area + area) * 2
  lda.w StationTable+4,y
  beq .done               ; no station animation for this area

  ; Append a 7-byte entry to the VRAM write queue for the next VBlank.
  ; $0330 is the queue length in bytes. With direct page at zero, $D0,x
  ; accesses the same WRAM as $7E00D0,x in the item loop.
  lda.l $7E0330
  tax
  lda #$0002
  sta $D0,x               ; transfer size: one tilemap word
  tya
  clc
  adc #StationTable
  adc !tile_state         ; frame offset: 0 or 2 bytes
  sta $D2,x               ; source address within bank $DF
  lda #$00DF
  sta $D4,x               ; source bank, high byte overwritten below
  lda.w StationTable+4,y
  sta $D5,x               ; destination VRAM word address
  txa
  clc
  adc #$0007
  sta.l $7E0330
.done
  rts

assert pc() <= $DFF610
