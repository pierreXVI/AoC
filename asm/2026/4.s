.section .text
.global _start

print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret


parse_barcode:
	# %rdi: barcode start
	# %rsi: barcode length

	push	%rbp
	mov		%rsp, %rbp
	sub		$0x18, %rsp
	sub		%rsi, %rsp
	and		$-16, %rsp
	# -0x08(%rbp) = barcode start
	# -0x10(%rbp) = barcode length
	# -0x18(%rbp) = buffer start: %rbp - ("barcode length" + 0x18)
	#         ... = buffer of "barcode length" bytes, starts at -0x18(%rbp)
	mov		%rdi, -0x08(%rbp)
	mov		%rsi, -0x10(%rbp)
	lea		-0x18(%rbp), %rax
	sub		%rsi, %rax
	mov		%rax, -0x18(%rbp)

	xor		%rcx, %rcx
.L_parse_barcode__start:
	inc		%rcx
	cmp		-0x10(%rbp), %rcx
	jge		.L_parse_barcode__end

	mov		-0x18(%rbp), %rdi
	mov		%rcx, %rsi
	movb	$'?', %dl
	call	fill_buffer_char

	xor		%rax, %rax					# %rax = index in buffer
	mov		-0x18(%rbp), %rdi			# %rdi = buffer start, filled with '?'
	mov		-0x08(%rbp), %rsi			# %rsi = barcode current char
										# %rcx = current number of instructions (= buffer length)
.L_parse_barcode__inner_start:
	mov		%rsi, %rdx
	sub		-0x08(%rbp), %rdx
	cmp		-0x10(%rbp), %rdx
	jge		.L_parse_barcode__end		# If finished inner loop, then %rcx works

	movb	(%rsi), %dl
	cmpb	$'?', %dl
	je		.L_parse_barcode__inner_continue

	cmpb	$'?', (%rdi, %rax)
	jne		.L_parse_barcode__inner_buffer_set
	movb	%dl, (%rdi, %rax)
.L_parse_barcode__inner_buffer_set:

	cmpb	%dl, (%rdi, %rax)
	jne		.L_parse_barcode__start		# %rcx does not work, continue

.L_parse_barcode__inner_continue:
	inc		%rsi
	inc		%rax
	cmp		%rcx, %rax
	jl		.L_parse_barcode__valid_buffer_index
	xor		%rax, %rax
.L_parse_barcode__valid_buffer_index:
	jmp		.L_parse_barcode__inner_start

.L_parse_barcode__end:

	mov		%rcx, %rax
	mov		%rbp, %rsp
	pop		%rbp
	ret


_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x20, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result

	movl	(%rbp), %edi		# int argc
	cmpl	$2, %edi
	jne		__wrong_argc
	mov		16(%rbp), %rdi		# const char *filename = argv[1]
	lea		-0x08(%rbp), %rsi
	lea		-0x10(%rbp), %rdx
	call	open_file

	# call	print_input
	# =================

	movq	$0, -0x18(%rbp)
	mov		-0x08(%rbp), %rbx			# %rbx = current position in input
.L_parse_line_start:
	mov		-0x08(%rbp), %rsi
	add		-0x10(%rbp), %rsi
	cmp		%rsi, %rbx
	jge		.L_parse_line_end

	mov		%rbx, %rdi
	sub		%rbx, %rsi
	call	line_length

	mov		%rbx, %rsi
	mov		%rdi, %rbx					# advance %rbx to next line

	mov		%rsi, %rdi
	mov		%rax, %rsi
	call	parse_barcode
	add		%rax, -0x18(%rbp)

	jmp		.L_parse_line_start
.L_parse_line_end:


	mov		-0x10(%rbp), %rdi
	call	allocate_memory
	mov		%rax, %rbx					# %rbx = allocated char buffer

	mov		%rbx, %rdi					# %rdi = current buffer char address
	mov		-0x08(%rbp), %rsi			# %rsi = current input char address
	mov		-0x08(%rbp), %rdx
	add		-0x10(%rbp), %rdx			# %rdx = input end
.L_join_start:
	cmp		%rdx, %rsi
	jge		.L_join_end

	movb	(%rsi), %cl
	cmpb	$'\n', %cl
	je		.L_join_continue

	movb	%cl, (%rdi)
	inc		%rdi
.L_join_continue:
	inc		%rsi
	jmp		.L_join_start
.L_join_end:

	mov		%rdi, %rsi
	sub		%rbx, %rsi
	mov		%rbx, %rdi
	call	parse_barcode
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
