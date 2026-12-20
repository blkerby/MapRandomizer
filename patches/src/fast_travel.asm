;; fast travel between map stations
;; nn_357
;;
;; Warp flow:
;;   1. Map screen, B pressed on another area's (collected) map:
;;      the pause map dissolves (mosaic up, brightness down together, 16 frames) to black.
;;   2. Game state 11h (unpausing - loading main gameplay), hooked at $82:9377:
;;      if a warp is pending, the destination room is loaded with the same routine that loading a
;;      save uses ($80:A07B start gameplay), on Map Rando's quick-reload path (no music waits).
;;      No load station or save data is touched.
;;      The music is loaded while the screen is still black. Samus is placed at the destination
;;      map station on the door side, facing forward (done from the map station PLM setup).
;;   3. State 11h carries on as normal into state 12h, which fades the new room in with the mosaic
;;      coming down as the brightness goes up.
;;
;; Map stations whose area map has been collected give off green sparkles (!sparkles_enabled): an invisible emitter
;; enemy projectile spawns sparkle projectiles (common sprite tile $28) that rise and blink out.
;; They use sprite palette 1 (an enemy palette, unused in map rooms), filled with the station greens.
;; The same emitter also swaps the station screen's green lines for concentric squares, by uploading
;; new graphics for the screen's 3 animation frames over the room's tiles (see warp_station_gfx).
;;
;; While a warpable area's map is on screen, "PRESS B TO WARP" is shown on the bottom row of the
;; map, in the room-name font. The text is pre-rendered by the randomizer (write_map_warp_text).

arch snes.cpu
lorom

!bank_82_free_space_start = $82be5a
!bank_82_free_space_end = $82be81

!bank_83_free_space_start = $83ba00
!bank_83_free_space_end = $83ba0c

!bank_84_free_space_start = $84f300
!bank_84_free_space_end = $84f32e

!bank_86_free_space_start = $86f4c9 
!bank_86_free_space_end = $86f600

!bank_8d_free_space_start = $8dc5dd  ; unused vanilla palette fx instructions
!bank_8d_free_space_end = $8dc5e4

!bank_df_free_space_start = $dfe3c2
!bank_df_free_space_end = $dfeb35   

;;; RAM
!warp_area = $1f4b          ; map area shown when B was pressed (destination)
!warp_pending = $1f4d       ; 0 = none, 1 = dissolving / loading, 2 = mosaic fade-in (state 12h)
!canwarp = $1c21            ; set when the pause menu was opened from a map station (vanilla unused)
!backup_area = $1F62        ; shared with map_area.asm (map area Samus is in)

incsrc "constants.asm"       ; Map Rando: !loadback_ready, !last_samus_map_y, ...

;;; Map Rando RAM not in constants.asm
!quick_reload = $1F60       ; fast_reload.asm

;;; Arrival position inside the (single-screen) map station room, relative to the screen.
;;; Door blocks are 0-1 and Eh-Fh, so these keep Samus clear of the door.
!warp_x_left = $0030        ; arrived through a left-side door (door direction = right)
!warp_x_right = $00D0       ; arrived through a right-side door (door direction = left)
!warp_y = $008B             ; standing height used by the old patch

;;; Mosaic layers ($57 bits 0-3: BG1, BG2, BG3, BG4)
!warp_dissolve_layers = $07  ; pause map: BG1 + BG2 + BG3 (BG3 has the PRESS B TO WARP text)
!warp_fadein_layers = $03    ; gameplay: BG1 + BG2 (BG3 is the HUD; use $07 to include it and FX)

;;; Map station sparkles
!sparkles_enabled = 0         ; 0 = no sparkles (the concentric-squares screen stays)
!sparkle_tile = $28           ; common sprite tile
!sparkle_origin_x = $0000     ; emitter position relative to the station PLM block's top-left
!sparkle_origin_y = $FFF8
!sparkle_spread_x = $001F     ; sparkles start within +-10h px (mask, centred) of the emitter
!sparkle_spread_y = $000F     ; and +-8 px
!sparkle_interval = $0008     ; new sparkle every 8..23 frames
!sparkle_life = $0018         ; each lives 24..39 frames
!sparkle_blink = $000A        ; blinks for its last 10 frames

;;; Station screen: the station PLM animates the screen through 3 frames of 2x2 BG tiles. Same VRAM
;;; addresses in every map room's tileset. Each frame is two rows of 2 tiles ($40 bytes per row).
!station_frame_1 = $02E0      ; tiles $02E $02F / $03E $03F (VRAM word addresses)
!station_frame_2 = $04E0      ; tiles $04E $04F / $05E $05F
!station_frame_3 = $22E0      ; tiles $22E $22F / $23E $23F
!station_gfx_refresh = $000F  ; also re-upload every 16 frames, in case the tiles were reloaded
                              ; while the emitter was still running

;;; Sparkle colours: tile $28 uses sprite palette 1 colours 11..14 (15-bit BGR: R + G*32 + B*1024)
!sparkle_centre = $3BEE       ; colour 11: centre pixel (near-white green glint)
!sparkle_inner_1 = $03E0      ; colour 12: inner ring (station bright green)
!sparkle_inner_2 = $03E0      ; colour 13: inner ring
!sparkle_outer = $0240        ; colour 14: outer arms (station mid green)

;;; "PRESS B TO WARP" text, pre-rendered in the room-name font by the randomizer
;;; (write_map_warp_text in patch.rs): 32 BG3 tiles + one BG2 frame row (columns 1..30).
;;; Fixed addresses: must match WARP_TEXT_GFX_ADDR / WARP_TEXT_FRAME_ADDR in patch.rs.
!warp_text_gfx = $dffc00     ; $200 bytes
!warp_text_frame = $dffe00   ; $3c bytes
!warp_text_state = $1f4f     ; 0 = hidden, 1 = shown (high byte: area), 2 = left the map screen
!room_name_option = $82fffa  ; map_area.asm: 0 = room names off

;;; Queue a VRAM transfer (same table format as map_area.asm's sram_to_gfx_dma)
macro queue_vram(src, dst, size)
    ldx $0330
    lda.w #<size>
    sta $D0,x
    lda.w #(<src>)&$FFFF
    sta $D2,x
    lda.w #(<src>)>>16
    sta $D4,x
    lda.w #<dst>
    sta $D5,x
    txa
    clc
    adc.w #$0007
    sta $0330
endmacro

;;; Vanilla hooks

org $8290F2                 ; game state Fh (paused): main pause routine call
    jsl warp_button_long

org $829377                 ; game state 11h: replaces JSR $8D96 (restore BG2 tilemap) + REP #$30
    rep #$30                ; (unpause_hook runs the BG2 restore itself unless warping)
    jsr unpause_hook

org $8293A7                 ; game state 12h: replaces JSL $80894D (handle fading in)
    jsl warp_fadein

org $848c9f
    jmp map_activation_hook

org $84B1A6                 ; map station PLM setup: replaces BNE (inactive station) + LDX $1C87,y
    jsr station_setup_hook  ; 
    nop
    nop

; Map station access PLMs: their draws leave both access blocks as plain solid (block type 8), so the
; station could only be used once per room. Keep the drawn tiles but use block type B, so both
; become working access blocks again once the animation ends (the draws don't touch the BTS, which
; stays 47h / 48h from the station setup). The block Samus touched stays solid during the animation.
; (Patched here rather than in the instruction lists at $84:AD86, which fast_saves.asm owns.)
;   right access PLM (on the right access block, R; the left access block L is 3 blocks left of it)
org $849F51                 ; $9F49: L = $8528
    dw $B528
org $849F57                 ; $9F55: R = $8129 (last draw)
    dw $B129
;   left access PLM (on L; R is 3 blocks right of it)
org $849F63                 ; $9F5B: R = $8128
    dw $B128
org $849F69                 ; $9F67: L = $8529 (last draw)
    dw $B529

;; Custom code - bank 82

org !bank_82_free_space_start

unpause_hook:
    stz !canwarp
    stz !warp_text_state
    lda !warp_pending
    cmp.w #$0001
    beq .warp
    cmp.w #$0002
    bne .normal
    stz !warp_pending       ; paused during the warp fade-in: drop the fade-in mosaic
    sep #$20
    stz $57
    rep #$20
.normal:
    jsr $8D96               ; run hi-jacked instruction: restore BG2 tilemap from pause menu
    rep #$30
    rts
.warp:
    ; No BG2 restore when warping: the backup is the old room's BG2,
    ; and start gameplay clears and redraws BG2 for the new room.
    jsl warp_load           ; returns into state 11h, which fades the new room in via state 12h
    rts

assert pc() <= !bank_82_free_space_end

;; Custom code - bank 84

org !bank_84_free_space_start
map_activation_hook:
    lda $1f5b
    sta !backup_area
    lda #$ffff
    sta !canwarp
    lda $0789
    bne .skipmsgbox
    jsl warp_station_sparkles_long ; first activation: start the sparkles straight away
    lda #$0014
    jmp $8ca2
.skipmsgbox:
    lda #$000c
    sta $0998
    jmp $8cac

station_setup_hook:         ; Y = PLM index, flags from AND #$00FF at $B1A3 (area map collected)
    beq .not_collected      ; (a warp destination always has its map collected)
    jsl warp_station_setup
.not_collected:
    ldx $1C87,y             ; hi-jacked instruction
    rts
assert pc() <= !bank_84_free_space_end

;; Custom code - bank DF

org !bank_df_free_space_start

;;; Runs every frame of game state Fh (paused).
warp_button_long:
    php
    rep #$30
    lda !warp_pending
    cmp.w #$0001
    beq .dissolve                ; dissolving: skip the pause routine (blocks input, hides map sprites)
    plp
    jsl $8290ff                  ; run the original main pause routine first
    php
    rep #$30

    ; --- PRESS B TO WARP text ---
    lda $0763                    ; pause menu mode: 0 = map screen
    beq .map_screen
    lda.w #$0002                 ; on another screen: our text is gone, re-check when back on the map
    sta !warp_text_state
    bra .done
.map_screen:
    lda $0727
    beq .update_text             ; idle map screen
    cmp.w #$000A                 ; new area map built, still black at the start of fade-in
    bne .check_b
.update_text:
    jsr warp_allowed
    bcc .want_hidden
    lda $1f5b                    ; shown state = 1 + area shown with (high byte): switching to
    xba                          ; another warpable area redraws the bottom row (map_area.asm),
    ora.w #$0001                 ; so draw the text again for the new area
    cmp !warp_text_state
    beq .check_b
    sta !warp_text_state
    jsr warp_text_show
    bra .check_b
.want_hidden:
    lda !warp_text_state
    beq .check_b
    and.w #$00FF
    cmp.w #$0001
    bne .mark_hidden             ; state 2: the map screen was redrawn, nothing of ours is on it
    jsr warp_text_hide
.mark_hidden:
    stz !warp_text_state

    ; --- B pressed: start the warp ---
.check_b:
    lda $05e1
    bit.w #$8000                 ; B newly pressed
    beq .done
    lda $0727                    ; menu index 0 = map screen, idle
    bne .done
    jsr warp_allowed
    bcc .done
    lda $1f5b
    sta !warp_area
    lda.w #$0001
    sta !warp_pending
    sep #$20
    lda.b #!warp_dissolve_layers ; mosaic on, block size 0
    sta $57
    rep #$20
    lda.w #$0038                 ; same select sound as start
    jsl $809049
.done:
    plp
    rtl

.dissolve:                       ; mosaic up and brightness down together (as $82:EF18 does)
    sep #$20
    lda $57
    cmp.b #$F0|!warp_dissolve_layers  ; block size Fh reached?
    beq .fade
    clc
    adc.b #$10
    sta $57
    lda $51
    and.b #$0F
    beq +
    dec
    sta $51                      ; 16 frames: brightness Fh -> 0 as the block size goes 0 -> Fh
+
    plp
    rtl
.fade:
    lda.b #$80                   ; black with forced blank: state 10h moves straight on to 11h
    sta $51
    rep #$20
    lda.w #$0001
    sta $0723
    sta $0725
    inc $0998                    ; game state 10h (unpausing - fading out)
    plp
    rtl

;;; Carry set if the map area on screen ($1F5B) can be warped to.
warp_allowed:
    lda !canwarp                 ; pause menu opened from a map station
    beq .no
    ldx $1f5b
    cpx !backup_area             ; not the area Samus is in
    beq .no
    lda.l $7ed908,x              ; that area's map collected
    and.w #$00ff
    beq .no
    txa
    asl
    tax
    lda.l warp_table,x           ; warp table entry, 0 = no warp
    beq .no
    lda.w #$000E                 ; not during the escape
    jsl $808233                  ; (start gameplay would also clear the escape timer)
    rep #$30
    bcs .no
    sec
    rts
.no:
    clc
    rts

;;; Draw PRESS B TO WARP on the bottom row of the map.
;;; Uses the room-name tile slot (VRAM $4600); warp_text_hide puts the room name tiles back.
warp_text_show:
    %queue_vram(!warp_text_gfx, $4600, $0200)
    %queue_vram(warp_text_tilemap, $5B00, $0040)
    %queue_vram(warp_text_tilemap, $5F00, $0040)   ; 2nd row for rooms with BG3 shift (as map_area.asm)
    %queue_vram(!warp_text_frame, $3B01, $003C)
    rts

;;; Put the bottom row back the way map_area.asm leaves it.
warp_text_hide:
    %queue_vram($707800, $4600, $0200)             ; room name tiles (rendered at pause start)
    lda.l !room_name_option
    beq .blank
    lda $1f5b
    cmp !backup_area
    bne .blank
    ; Samus's area with room names on: same as map_area.asm write_room_name
    %queue_vram($707A00, $5B00, $0040)
    %queue_vram($707A00, $5F00, $0040)
    ldx $0330
    lda.l $707C02                ; frame size
    sta $D0,x
    lda.w #$7C04                 ; frame data
    sta $D2,x
    lda.w #$0070
    sta $D4,x
    lda.l $707C00                ; frame VRAM address
    sta $D5,x
    txa
    clc
    adc.w #$0007
    sta $0330
    rts
.blank:
    ; any other case: same as map_area.asm for an area that isn't Samus's
    %queue_vram($707C40, $3B01, $003C)             ; fill bottom frame
    %queue_vram($707D00, $5B00, $0200)             ; clear name
    %queue_vram($707D00, $5F00, $0200)
    rts

warp_text_tilemap:               ; BG3 tiles C0h..DFh (VRAM $4600), as map_area.asm write_room_name_tiles
    !i = 0
    while !i < 32
        dw $2CC0+!i
        !i #= !i+1
    endwhile

;;; Loads the destination room. Called from game state 11h; the screen is in forced blank.
;;; Mirrors game state 6 ($82:8000), with the load station step done from the warp door instead.
warp_load:
    php
    phb
    pea $8000                    ;\
    plb                          ;} DB = $80
    plb                          ;/
    rep #$30

    sep #$20                     ; mosaic off, and keep it off when $8E19 restores it later
    stz $57
    stz $0774
    rep #$20

    jsl $8085C6                  ; save explored bits ($1F5B = current area here)
    rep #$30

    ; --- load station step ($80:C437), from the warp door ---
    lda !warp_area
    asl
    tax
    lda.l warp_table,x
    sta $078D                    ; door pointer
    tax
    lda.l $830006,x              ;\
    and.w #$00FF                 ;|
    xba                          ;} layer 1 X = BG1 X offset = screen X * 100h
    sta $0911                    ;|
    sta $091D                    ;/
    lda.l $830007,x              ;\
    and.w #$00FF                 ;|
    xba                          ;} layer 1 Y = BG1 Y offset = screen Y * 100h
    sta $0915                    ;|
    sta $091F                    ;/
    stz $B1                      ; BG1 X scroll = 0
    stz $B3                      ; BG1 Y scroll = 0

    lda.l $830003,x              ;\
    and.w #$0003                 ;} door direction: 0 = moving right, 1 = moving left
    bne .arrive_right
    lda.w #!warp_x_left
    ldx.w #$0001                 ; pose: facing right, standing
    ldy.w #$0008                 ; pose direction: right, movement type: standing
    bra .place
.arrive_right:
    lda.w #!warp_x_right
    ldx.w #$0002                 ; pose: facing left, standing
    ldy.w #$0004                 ; pose direction: left, movement type: standing
.place:
    clc
    adc $0911
    sta $0AF6                    ; Samus X position
    sta $0B10                    ; Samus previous X position
    stx $0A1C                    ; pose
    stx $0A20                    ; previous pose
    sty $0A1E                    ; pose direction / movement type
    sty $0A22                    ; previous pose direction / movement type
    lda.w #!warp_y
    clc
    adc $0915
    sta $0AFA                    ; Samus Y position
    sta $0B14                    ; Samus previous Y position
    stz $0B2C                    ; Y subspeed
    stz $0B2E                    ; Y speed
    stz $0B42                    ; X extra run subspeed
    stz $0B44                    ; X extra run speed
    stz $0B46                    ; X base subspeed
    stz $0B48                    ; X base speed
    lda.w #$E695                 ;\
    sta $0A42                    ;} normal Samus handlers (same values fast_reload.asm uses)
    lda.w #$E725                 ;|
    sta $0A44                    ;/
    stz $05F7                    ; enable mini-map

    ; --- load the room (Map Rando quick-reload path: no music waits, flag clears itself) ---
    lda.w #$0001
    sta !quick_reload
    jsl $80A07B                  ; start gameplay
    rep #$30
    stz !loadback_ready          ; this is not a save load: no load-back to the previous slot

    ; --- let the new music finish loading while the screen is black (no stutter in the fade-in) ---
    ldx.w #$00F0                 ; give up after 240 frames
.music_wait:
    phx
    jsl $808F0C                  ; handle music queue
    jsl $808338                  ; wait for NMI
    jsl $808EF4                  ; carry set if music is still queued
    rep #$30
    plx
    bcc .music_done
    dex
    bne .music_wait
.music_done:

    ; --- area / map (what area_cross_hook and start_game_hook do) ---
    jsl $80858C                  ; load explored bits for the new area ($1F5B set by load_area)
    rep #$30
    lda $1F5B
    sta !backup_area
    jsl $85A290                  ; load_bg3_map_tiles_wrapper (map_area.asm)
    rep #$30
    jsr update_hud_tilemap

    ; --- rest of game state 6 ($82:8063..8123) ---
    lda.w #$0800                 ; BG2 size fix (new_game.asm gameplay_start)
    sta $098E
    jsl $809A79                  ; initialise HUD
    rep #$30
    ldx.w #$001E                 ;\
.samus_palette:                  ;|
    lda.l $7EC180,x              ;|
    sta.l $7EC380,x              ;} target Samus palette = Samus palette
    dex                          ;|
    dex                          ;|
    bpl .samus_palette           ;/
    jsl $868000                  ; enable enemy projectiles
    jsl $8483AD                  ; enable PLMs
    jsl $8DC4C2                  ; enable palette FX objects
    jsl $90AD22                  ; reset projectile data
    jsl $908E0F                  ; set liquid physics type
    rep #$30
    lda.w #$0006                 ;\
    sta $0DA0                    ;|
.enemy_tiles:                    ;|
    jsl $A08CD7                  ;} transfer enemy tiles to VRAM and initialise enemies (7 frames)
    jsl $808338                  ;|
    rep #$30                     ;|
    dec $0DA0                    ;|
    bpl .enemy_tiles             ;/
    ldx.w #$01FE                 ;\
.palettes:                       ;|
    lda.l $7EC200,x              ;|
    sta.l $7EC000,x              ;} palettes = target palettes (state 12h fades in with brightness)
    dex                          ;|
    dex                          ;|
    bpl .palettes                ;/

    sep #$20
    lda.b #$F0|!warp_fadein_layers  ; start the fade-in at full mosaic
    sta $57
    rep #$20
    lda.w #$0002
    sta !warp_pending            ; mosaic fade-in runs in state 12h (warp_fadein)
    stz !warp_area
    plb
    plp
    rtl

;;; State 12h (unpausing - fading in), every frame. Replaces JSL $80894D at $82:93A7.
;;; After a warp, the mosaic comes down as the brightness goes up.
warp_fadein:
    jsl $80894D                  ; hi-jacked instruction: handle fading in
    php
    rep #$30
    lda !warp_pending
    cmp.w #$0002
    bne .done
    sep #$20
    lda $51
    and.b #$0F
    eor.b #$0F                   ; block size = 15 - brightness
    beq .finished
    asl
    asl
    asl
    asl
    ora.b #!warp_fadein_layers
    sta $57
    bra .done
.finished:
    stz $57
    rep #$20
    stz !warp_pending
.done:
    plp
    rtl

;;; Map station PLM setup ($84:B18B), when this area's map is collected. Y = PLM index, DB = $84.
;;; Starts the station sparkles, and on a warp arrival stands Samus next to the station on the
;;; door side, facing forward.
warp_station_setup:
    php
    rep #$30
    phx
    phy
    jsr warp_station_sparkles
    rep #$30
    lda !warp_pending
    cmp.w #$0001
    bne .done

    ; The station's access blocks are 2 to the left and 1 to the right of the PLM block, and
    ; Samus activates it from just beyond them. Stand on the side the warp door is on.
    lda $0791                    ; door direction (set from the warp door by start gameplay)
    and.w #$0003
    bne .right                   ; 1 = moving left: the door is on the right of the room
    lda.w #$FFD8                 ; 0 = moving right, door on the left: centre of the block 3 left
    bra .place
.right:
    lda.w #$0028                 ; centre of the block 2 to the right
.place:
    sta $12
    lda $1C87,y
    lsr
    sta $4204                    ; dividend = block number
    sep #$20
    lda $07A5                    ; divisor = room width in blocks
    sta $4206
    rep #$20
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    lda $4216                    ; remainder = column
    asl
    asl
    asl
    asl
    clc
    adc $12
    sta $0AF6                    ; Samus X position
    sta $0B10                    ; Samus previous X position
    lda $4214                    ; quotient = row
    asl
    asl
    asl
    asl
    ora.w #$000B                 ; height the station's activation check uses ($84:B164)
    sta $0AFA                    ; Samus Y position
    sta $0B14                    ; Samus previous Y position
    lda $09A2                    ; equipped items
    and.w #$0021                 ; varia / gravity
    beq +
    lda.w #$009B                 ; facing forward - varia/gravity suit
+                                ; (A = 0: facing forward - power suit)
    sta $0A1C                    ; pose
    sta $0A20                    ; previous pose
    stz $0A1E                    ; pose direction / movement type
    stz $0A22
.done:
    ply
    plx
    plp
    rtl

;;; Map station activation (first time): start the sparkles for the station PLM being processed.
warp_station_sparkles_long:
    php
    rep #$30
    phx
    phy
    ldy.w #$004E                 ; find the map station PLM ($B6D3) among the PLMs
.find:
    lda $1C37,y                  ; PLM ID
    cmp.w #$B6D3
    beq .found
    dey
    dey
    bpl .find
    bra .done                    ; not found
.found:
    jsr warp_station_sparkles
.done:
    ply
    plx
    plp
    rtl

;;; Spawn the station emitter: it keeps the concentric-squares screen uploaded and, with sparkles
;;; enabled, gives off sparkles. Y = PLM index (preserved).
;;; Sparkles need sprite palette 1, so they're left out if the room has enemies (they use it);
;;; the screen-only emitter is spawned instead.
warp_station_sparkles:
if !sparkles_enabled != 0
    ldx $07CF                    ; enemy population pointer (bank $A1)
    lda.l $A10000,x
    cmp.w #$FFFF
    bne .screen_only
    ldx.w #$001E                 ; colours 1..15
.colours:
    lda.l warp_sparkle_colours-2,x
    sta.l $7EC120,x              ; sprite palette 1
    sta.l $7EC320,x              ; and its target, so fades end up with these colours
    dex
    dex
    bne .colours
    ldx.w #warp_sparkle_emitter
    bra .spawn
endif
.screen_only:
    ldx.w #warp_station_screen
.spawn:
    lda $1C87,y                  ; parameter: station block level data index
    phy
    txy
    jsl $868097                  ; spawn enemy projectile using room graphics
    ply
    rts

;;; Upload the concentric-squares station screen over the room's station tiles. Called by the
;;; sparkle emitter. Preserves X and Y.
warp_station_gfx_upload:
    phx
    %queue_vram(warp_station_gfx+$000, !station_frame_1, $0040)
    %queue_vram(warp_station_gfx+$040, !station_frame_1+$100, $0040)
    %queue_vram(warp_station_gfx+$080, !station_frame_2, $0040)
    %queue_vram(warp_station_gfx+$0C0, !station_frame_2+$100, $0040)
    %queue_vram(warp_station_gfx+$100, !station_frame_3, $0040)
    %queue_vram(warp_station_gfx+$140, !station_frame_3+$100, $0040)
    plx
    rtl

;;; Station screen graphics: 3 frames of a 16x16 image. The green screen is redrawn with palette 4
;;; colours Bh (bright line green), Ch (mid green) and Dh (screen background), the same in every
;;; theme; the border, highlight and station body are the vanilla frame 1 pixels.
warp_station_gfx:
    ; frame 1, top row
    db $3F,$FF,$7F,$FF,$60,$F8,$67,$F8,$6F,$E7,$6C,$E4,$6D,$E4,$6C,$E4
    db $3F,$FF,$60,$FF,$5F,$FF,$5F,$FF,$58,$FF,$5B,$FF,$5B,$FF,$5B,$FF
    db $FC,$FF,$FE,$FF,$06,$07,$F6,$07,$F6,$E7,$36,$27,$B6,$27,$36,$27
    db $FC,$FF,$02,$FF,$FA,$FF,$FA,$FF,$1A,$FF,$DA,$FF,$DA,$FF,$DA,$FF
    ; frame 1, bottom row
    db $6F,$E7,$6F,$E0,$60,$E0,$7F,$FF,$3F,$FF,$0C,$F1,$0C,$F1,$0C,$F1
    db $58,$FF,$5F,$FF,$5F,$FF,$60,$FF,$3F,$FF,$01,$FF,$01,$FF,$01,$FF
    db $F6,$E7,$F6,$07,$06,$07,$FE,$FF,$FC,$FF,$30,$8F,$30,$8F,$30,$8F
    db $1A,$FF,$FA,$FF,$FA,$FF,$06,$FF,$FC,$FF,$80,$FF,$80,$FF,$80,$FF
    ; frame 2, top row
    db $3F,$FF,$7F,$E0,$67,$DF,$60,$D8,$77,$D0,$77,$D3,$76,$D2,$77,$D3
    db $3F,$FF,$7F,$FF,$78,$FF,$7F,$FF,$6F,$FF,$6C,$FF,$6D,$FF,$6C,$FF
    db $FC,$FF,$FE,$03,$FE,$FB,$0E,$0B,$EE,$0B,$EE,$CB,$6E,$4B,$EE,$CB
    db $FC,$FF,$FE,$FF,$06,$FF,$F6,$FF,$F6,$FF,$36,$FF,$B6,$FF,$36,$FF
    ; frame 2, bottom row
    db $77,$D0,$70,$D0,$7F,$DF,$7F,$E0,$3F,$FF,$0C,$F1,$0C,$F1,$0C,$F1
    db $6F,$FF,$6F,$FF,$60,$FF,$7F,$FF,$3F,$FF,$01,$FF,$01,$FF,$01,$FF
    db $EE,$0B,$0E,$0B,$FE,$FB,$FE,$07,$FC,$FF,$30,$8F,$30,$8F,$30,$8F
    db $F6,$FF,$F6,$FF,$06,$FF,$FE,$FF,$FC,$FF,$80,$FF,$80,$FF,$80,$FF
    ; frame 3, top row
    db $3F,$FF,$60,$E0,$47,$D8,$47,$DF,$58,$C8,$5B,$C8,$5B,$C9,$5B,$C8
    db $3F,$FF,$7F,$FF,$7F,$FF,$78,$FF,$77,$FF,$77,$FF,$76,$FF,$77,$FF
    db $FC,$FF,$02,$03,$FA,$03,$FA,$F3,$1A,$13,$DA,$13,$DA,$93,$DA,$13
    db $FC,$FF,$FE,$FF,$FE,$FF,$0E,$FF,$EE,$FF,$EE,$FF,$6E,$FF,$EE,$FF
    ; frame 3, bottom row
    db $58,$C8,$5F,$CF,$5F,$C0,$60,$E0,$3F,$FF,$0C,$F1,$0C,$F1,$0C,$F1
    db $77,$FF,$70,$FF,$7F,$FF,$7F,$FF,$3F,$FF,$01,$FF,$01,$FF,$01,$FF
    db $1A,$13,$FA,$F3,$FA,$03,$06,$07,$FC,$FF,$30,$8F,$30,$8F,$30,$8F
    db $EE,$FF,$0E,$FF,$FE,$FF,$FE,$FF,$FC,$FF,$80,$FF,$80,$FF,$80,$FF

warp_sparkle_colours:            ; sprite palette 1, colours 1..15
    dw $0000, $0000, $0000, $0000, $0000          ; 1..5   unused by tile $28
    dw $0000, $0000, $0000, $0000, $0000          ; 6..10  unused
    dw !sparkle_centre, !sparkle_inner_1, !sparkle_inner_2, !sparkle_outer  ; 11..14
    dw $0000                                      ; 15     unused

;;; Copy of update_hud_tilemap from item_dots_disappear.asm (it has no fixed address).
;;; Builds the HUD mini-map source tilemap at $70:3000 with collected item dots removed.
update_hud_tilemap:
    jsl $85A280                  ; load_bg3_map_tilemap_wrapper (map_area.asm)
    ldx $07BB                    ; room state pointer
    lda.l $8F0010,x
    tax                          ; extra room data pointer
    lda.l $B80007,x
    tax                          ; dynamic tile data in bank $E4
    lda.w #$3000
    sta $03
    lda.w #$0070
    sta $05
    lda.l $E40000,x
    sta $06                      ; number of records
    beq .done
    inx
    inx
.item_loop:
    lda.w #$0000
    sep #$20
    lda.l $E40000,x
    phx
    tax
    lda.l $7ED870,x
    plx
    and.l $E40001,x
    bne .skip                    ; item collected: keep the tile without the dot
    rep #$20
    lda.l $E40002,x              ; tilemap offset
    tay
    lda.l $E40004,x              ; tilemap word
    sta [$03],y
.skip:
    rep #$20
    txa
    clc
    adc.w #$0006
    tax
    dec $06
    bne .item_loop
.done:
    stz !last_samus_map_y        ; force the mini-map to redraw
    rts

assert pc() <= !bank_df_free_space_end

;; Custom code - bank 86 (enemy projectiles)

org !bank_86_free_space_start

;                       init AI,          pre-instruction,  instruction list
;                       X/Y radius, properties ($2000: no Samus collision, $1000: high priority),
;                       hit / shot instruction lists
warp_sparkle_emitter:            ; station screen + sparkles
    dw warp_sparkle_emitter_init, warp_sparkle_emitter_pre, warp_sparkle_emitter_list
    db $00, $00
    dw $3000, $0000, $84FC
warp_station_screen:             ; station screen only
    dw warp_sparkle_emitter_init, warp_station_screen_pre, warp_sparkle_emitter_list
    db $00, $00
    dw $3000, $0000, $84FC
warp_sparkle:
    dw warp_sparkle_init, warp_sparkle_pre, warp_sparkle_list
    db $00, $00
    dw $3000, $0000, $84FC

warp_sparkle_emitter_list:       ; invisible
    dw $7FFF, $8000              ; blank spritemap
    dw $81AB, warp_sparkle_emitter_list

warp_sparkle_list:
    dw $7FFF, warp_sparkle_spritemap
    dw $8154                     ; delete

;;; Y = enemy projectile index, $1993 = station block level data index
warp_sparkle_emitter_init:
    php
    sei                          ; the door transition IRQ uses the maths registers
    lda $1993
    lsr
    sta $4204                    ; dividend = block number
    sep #$20
    lda $07A5                    ; divisor = room width in blocks
    sta $4206
    rep #$20
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    nop
    lda $4216                    ; remainder = column
    asl
    asl
    asl
    asl
    clc
    adc.w #!sparkle_origin_x
    sta $1A4B,y                  ; X position
    lda $4214                    ; quotient = row
    asl
    asl
    asl
    asl
    clc
    adc.w #!sparkle_origin_y
    sta $1A93,y                  ; Y position
    plp
    lda.w #$0000
    sta $19BB,y                  ; graphics / palette index
    lda $05B8
    eor.w #$8000
    sta $1AB7,y                  ; NMI counter last frame: never matches, so the screen uploads at once
    rts

;;; X = enemy projectile index
warp_sparkle_emitter_pre:
    jsr warp_station_screen_pre
    dec $19DF,x                  ; timer
    bpl .done
    jsl $808111                  ; random number
    and.w #$000F
    clc
    adc.w #!sparkle_interval
    sta $19DF,x
    txa                          ; parameter: emitter index
    ldy.w #warp_sparkle
    jsl $868097
.done:
    rts

;;; X = enemy projectile index (preserved)
warp_station_screen_pre:
    ; Station screen: upload the squares whenever the emitter missed a frame (pause, door
    ; transition: the room's tiles get reloaded then), and every 16 frames as a backstop.
    lda $05B8                    ; NMI counter
    dec
    cmp $1AB7,x                  ; (X velocity: unused by the emitter, holds last frame's counter)
    bne .upload
    and.w #!station_gfx_refresh
    bne .no_upload
.upload:
    jsl warp_station_gfx_upload
.no_upload:
    lda $05B8
    sta $1AB7,x
    rts

;;; Y = enemy projectile index, $1993 = emitter index
warp_sparkle_init:
    ldx $1993
    jsl $808111
    and.w #!sparkle_spread_x
    sec
    sbc.w #(!sparkle_spread_x+1)/2
    clc
    adc $1A4B,x
    sta $1A4B,y                  ; X position
    jsl $808111
    and.w #!sparkle_spread_y
    sec
    sbc.w #(!sparkle_spread_y+1)/2
    clc
    adc $1A93,x
    sta $1A93,y                  ; Y position
    jsl $808111
    and.w #$3FFF
    clc
    adc.w #$4000
    sta $1ADB,y                  ; rise speed: 0.25..0.5 px per frame (subpixels)
    jsl $808111
    and.w #$000F
    clc
    adc.w #!sparkle_life
    sta $19DF,y                  ; lifetime
    lda.w #$0200
    sta $19BB,y                  ; sprite palette 1, tile index 0
    rts

;;; X = enemy projectile index
warp_sparkle_pre:
    lda $1A6F,x                  ;\
    sec                          ;|
    sbc $1ADB,x                  ;|
    sta $1A6F,x                  ;} rise
    lda $1A93,x                  ;|
    sbc.w #$0000                 ;|
    sta $1A93,x                  ;/
    dec $19DF,x
    bmi .delete
    lda $19DF,x
    cmp.w #!sparkle_blink
    bcs .show
    lsr                          ; blinking: hidden on odd frames
    bcc .show
    lda.w #$8000                 ; blank spritemap
    sta $1B6B,x
    rts
.show:
    lda.w #warp_sparkle_spritemap
    sta $1B6B,x
    rts
.delete:
    stz $1997,x                  ; delete
    rts

assert pc() <= !bank_86_free_space_end

;; Custom data - bank 8D (enemy projectile spritemaps are read from bank $8D)

org !bank_8d_free_space_start

warp_sparkle_spritemap:
    dw $0001                     ; 1 entry
    dw $01FC                     ; X offset -4 (9-bit), 8x8
    db $FC                       ; Y offset -4
    dw $3000|!sparkle_tile       ; priority 3, palette 0 (+ projectile palette 1), tile

assert pc() <= !bank_8d_free_space_end

;;; warp pointer table (filled in by write_map_warp_table)

org !bank_83_free_space_start ;; (ba00)

warp_table:
    dw $0000,$0000,$0000,$0000,$0000,$0000
assert pc() <= !bank_83_free_space_end
