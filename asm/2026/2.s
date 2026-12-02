.section .text
.global _start

print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret


label_to_id:
	# %rdi: char label
	# roygbv
	cmp		$'r', %dil
	je		.L_label_to_id__r
	cmpb	$'o', %dil
	je		.L_label_to_id__o
	cmpb	$'y', %dil
	je		.L_label_to_id__y
	cmpb	$'g', %dil
	je		.L_label_to_id__g
	cmpb	$'b', %dil
	je		.L_label_to_id__b
	cmpb	$'v', %dil
	je		.L_label_to_id__v

	push	%rdi
	lea		wrong_char_msg(%rip), %rdi
	mov		$wrong_char_msg_len, %rsi
	call	print_string
	mov		%rsp, %rdi
	mov		$1, %rsi
	call	print_string
	movb	$'\n', (%rsp)
	mov		%rsp, %rdi
	mov		$1, %rsi
	call	print_string
	jmp		__exit_1

.L_label_to_id__r:
	xor		%rax, %rax
	ret
.L_label_to_id__o:
	mov		$1, %rax
	ret
.L_label_to_id__y:
	mov		$2, %rax
	ret
.L_label_to_id__g:
	mov		$3, %rax
	ret
.L_label_to_id__b:
	mov		$4, %rax
	ret
.L_label_to_id__v:
	mov		$5, %rax
	ret


move:
	# %rdi: current id, updated on output
	# %dil: next char
	push	%rdi
	movb	%sil, %dil
	call	label_to_id
	mov		%rax, %rdi
	cmp		(%rsp), %rax
	jg		.L_move__to_right
	add		$6, %rax
.L_move__to_right:
	sub		(%rsp), %rax
	add		$0x8, %rsp
	ret


_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x60, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result
	# -0x28(%rbp) = current id
	# -0x30(%rbp) = number of 'r'
	# -0x38(%rbp) = number of 'o'
	# -0x40(%rbp) = number of 'y'
	# -0x48(%rbp) = number of 'g'
	# -0x50(%rbp) = number of 'v'
	# -0x58(%rbp) = number of 'b'

	movl	(%rbp), %edi		# int argc
	cmpl	$2, %edi
	jne		__wrong_argc
	mov		16(%rbp), %rdi		# const char *filename = argv[1]
	lea		-0x08(%rbp), %rsi
	lea		-0x10(%rbp), %rdx
	call	open_file

	# call	print_input
	# =================

	# Part 1
	movq	$0, -0x18(%rbp)
	movq	$0, -0x28(%rbp)
	mov		-0x08(%rbp), %rbx
.L_parse_line_p1:
	mov		-0x08(%rbp), %rsi	# %rsi = memory start
	add		-0x10(%rbp), %rsi	# 		+ length = memory end
	cmp		%rsi, %rbx
	jge	 	.L_end_parse_p1
	movb	(%rbx), %sil
	cmpb	$'\n', %sil
	je		.L_end_parse_p1

	mov		-0x28(%rbp), %rdi
	call	move
	mov		%rdi, -0x28(%rbp)
	add		%rax, -0x18(%rbp)
	inc		%rbx
	jmp		.L_parse_line_p1
.L_end_parse_p1:

	# Part 2
	movq	$0, -0x20(%rbp)

# Count chars
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	movb	$'r', %dl
	call	count_char
	mov		%rax, -0x30(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	movb	$'o', %dl
	call	count_char
	mov		%rax, -0x38(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	movb	$'y', %dl
	call	count_char
	mov		%rax, -0x40(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	movb	$'g', %dl
	call	count_char
	mov		%rax, -0x48(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	movb	$'v', %dl
	call	count_char
	mov		%rax, -0x50(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	movb	$'b', %dl
	call	count_char
	mov		%rax, -0x58(%rbp)
# ================


	mov		$1, %rdi			# shift = 1
	mov		-0x30(%rbp), %rax
	imul	$6, %rax			# %rax = 6 * r

	mov		-0x58(%rbp), %rsi	# %rsi = b
	test	%rsi, %rsi
	jz		.L_no_b
	imul	$6, %rsi
	add		%rsi, %rax			# %rax += 6 * b
	sub		%rdi, %rax			# %rax -= shift
	mov		$1, %rdi			# shift = 1
	jmp		.L_b_done
.L_no_b:
	inc		%rdi				# shift += 1
.L_b_done:

	mov		-0x50(%rbp), %rsi	# %rsi = v
	test	%rsi, %rsi
	jz		.L_no_v
	imul	$6, %rsi
	add		%rsi, %rax			# %rax += 6 * v
	sub		%rdi, %rax			# %rax -= shift
	mov		$1, %rdi			# shift = 1
	jmp		.L_v_done
.L_no_v:
	inc		%rdi
.L_v_done:

	mov		-0x48(%rbp), %rsi	# %rsi = g
	test	%rsi, %rsi
	jz		.L_no_g
	imul	$6, %rsi
	add		%rsi, %rax			# %rax += 6 * g
	sub		%rdi, %rax			# %rax -= shift
	mov		$1, %rdi			# shift = 1
	jmp		.L_g_done
.L_no_g:
	inc		%rdi
.L_g_done:

	mov		-0x40(%rbp), %rsi	# %rsi = y
	test	%rsi, %rsi
	jz		.L_no_y
	imul	$6, %rsi
	add		%rsi, %rax			# %rax += 6 * y
	sub		%rdi, %rax			# %rax -= shift
	mov		$1, %rdi			# shift = 1
	jmp		.L_y_done
.L_no_y:
	inc		%rdi
.L_y_done:

	mov		-0x38(%rbp), %rsi	# %rsi = o
	test	%rsi, %rsi
	jz		.L_no_o
	imul	$6, %rsi
	add		%rsi, %rax			# %rax += 6 * o
	sub		%rdi, %rax			# %rax -= shift
	mov		$1, %rdi			# shift = 1
	jmp		.L_o_done
.L_no_o:
	inc		%rdi
.L_o_done:

	mov		%rax, -0x20(%rbp)

	# =================
	lea		part_1_msg(%rip), %rdi
	mov		$part_1_msg_len, %rsi
	call 	print_string
	mov		-0x18(%rbp), %rdi
	call	print_u64

	lea		part_2_msg(%rip), %rdi
	mov		$part_2_msg_len, %rsi
	call 	print_string
	mov		-0x20(%rbp), %rdi
	call	print_u64

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	close_file

	mov		$60, %rax
	xor		%rdi, %rdi
	syscall

__wrong_argc:
	push	%rdi
	lea		wrong_argc_msg(%rip), %rdi
	mov		$wrong_argc_msg_len, %rsi
	call	print_string

	pop		%rdi
	dec		%rdi
	call	print_u64

__exit_1:
	mov		$60, %rax
	mov		$1, %rdi
	syscall


.section .data
part_1_msg:
	.ascii "Part 1: "
part_1_msg_len = . - part_1_msg
part_2_msg:
	.ascii "Part 2: "
part_2_msg_len = . - part_2_msg

wrong_argc_msg:
	.ascii "ERROR: Wrong number of arguments. Expected 1 but got "
wrong_argc_msg_len = . - wrong_argc_msg

wrong_char_msg:
	.ascii "ERROR: Wrong char, expected one of roygbv but got "
wrong_char_msg_len = . - wrong_char_msg
