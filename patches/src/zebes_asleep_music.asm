lorom

!bank_82_freespace_start = $82FE80
!bank_82_freespace_end = $82FF00

; Hook room header loading after songset and track have been set.
org $82DF4A
    jsr music_load_hook

; Only door transitions can reuse the previous room's songset.
org $82E4AD
    jsl load_door_music

org !bank_82_freespace_start
music_load_hook:
    ; Select the regional songset for common tracks too, so starting or
    ; reloading here prepares the music for the surrounding rooms.
    phx
    ldx $07C9
    cpx #$0003
    bcc done
    cpx #$0006
    bcs done

    lda $07CB
    cmp #$0009  ; Crateria Space Pirates
    bne return_to_crateria_check
    lda $7ED820
    lsr
    bcs done    ; Zebes awake

    lda #$0006
    sta $07CB
    lda $09D0
    beq done    ; No PBs -> keep track 5 (storm)
    lda #$0007  ; PBs -> no storm
    bra set_area_track

return_to_crateria_check:
    cmp #$000C  ; Return to Crateria
    bne wrecked_ship_check
    lda $09D0
    bne done    ; Keep Return to Crateria with PBs

    lda $7ED820
    lsr
    bcs .zebes_awake
    lda #$0036  ; Intro
    sta $07CB
    bra done

.zebes_awake:
    lda #$0006  ; Plain storm
    sta $07CB
    bra set_area_track

wrecked_ship_check:
    cmp #$0030
    bne done
    lda $7ED82B
    lsr
    bcc done    ; Phantoon alive
    lda #$0006  ; Power on

set_area_track:
    cpx #$0005  ; Preserve the item/elevator and Statues hallway tracks.
    bne done
    sta $07C9

done:
    plx
    lda $0006,x  ; Run hijacked instruction
    rts

assert pc() <= !bank_82_freespace_end

org $82B650
load_door_music:
    lda $07C9
    cmp #$0003  ; Item/elevator
    beq .common
    cmp #$0004  ; Statues hallway
    bne .load
.common:
    lda $07CB
    cmp #$0024  ; Torizos and Ridley need their boss music later in the room.
    beq .load
    ; Match the loaded songset for both the songset and track comparisons.
    lda $07F3
    sta $07CB
.load:
    jml $82E071
assert pc() <= $82B672
