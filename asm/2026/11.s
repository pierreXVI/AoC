.section .text
.global _start

# struct {
#     int64_t add_v;	// 0x00
#     int64_t cond_v;	// 0x08
#     char add;			// 0x10
#     char cond;		// 0x11
# } instruction_t;		// size: 0x12 bytes

parse_input:
	# %rdi: input start
	# %rsi: instruction_t instructions[]
	# %rdx: instruction count

	push	%rbp
	mov		%rsp, %rbp
	sub		$0x10, %rsp

.L_parse_input__start:
	test	%rdx, %rdx
	jz		.L_parse_input__end

	add		$6, %rdi				# Skip "acc = "
	cmpb	$'a', (%rdi)
	je		.L_parse_input__add
	movb	$0, 0x10(%rsi)			# set add = 0

	mov		%rsi, -0x08(%rbp)
	mov		%rdx, -0x10(%rbp)
	mov		$1024, %rsi				# TODO: use true buffer size?
	call	parse_i64
	mov		-0x08(%rbp), %rsi
	mov		-0x10(%rbp), %rdx
	mov		%rax, 0x00(%rsi)		# set add_v from input

	add		$6, %rdi				# Skip " - acc"
	jmp		.L_parse_input__cond
.L_parse_input__add:
	movb	$1, 0x10(%rsi)			# set add = 1
	add		$6, %rdi				# Skip "acc + "
	mov		%rsi, -0x08(%rbp)
	mov		%rdx, -0x10(%rbp)
	mov		$1024, %rsi				# TODO: use true buffer size?
	call	parse_i64
	mov		-0x08(%rbp), %rsi
	mov		-0x10(%rbp), %rdx
	mov		%rax, 0x00(%rsi)		# set add_v from input

.L_parse_input__cond:
	movb	$0, 0x11(%rsi)			# set cond = 0 by default
	cmpb	$'\n', (%rdi)
	je		.L_parse_input__done
	add		$8, %rdi				# Skip " if acc "
	movb	(%rdi), %al
	movb	%al, 0x11(%rsi)			# set cond = '<' or '>' from input
	add		$2, %rdi				# Skip "< " or "> "
	mov		%rsi, -0x08(%rbp)
	mov		%rdx, -0x10(%rbp)
	mov		$1024, %rsi				# TODO: use true buffer size?
	call	parse_i64
	mov		-0x08(%rbp), %rsi
	mov		-0x10(%rbp), %rdx
	mov		%rax, 0x08(%rsi)
.L_parse_input__done:

	inc		%rdi					# Skip '\n'
	add		$0x12, %rsi
	dec		%rdx
	jmp		.L_parse_input__start
.L_parse_input__end:
	mov		%rbp, %rsp
	pop		%rbp
	ret


apply_instruction:
	# %rdi: acc
	# %rsi: instruction_t *instruction
	# Uses %rax, %rdi, %rsi

	mov		%rdi, %rax						# %rax = acc by default

	cmpb	$'<', 0x11(%rsi)
	je		.L_apply_instruction__less
	cmpb	$'>', 0x11(%rsi)
	je		.L_apply_instruction__greater
	jmp		.L_apply_instruction__valid
.L_apply_instruction__less:
	cmp		0x08(%rsi), %rdi
	jge		.L_apply_instruction_skip
	jmp		.L_apply_instruction__valid
.L_apply_instruction__greater:
	cmp		0x08(%rsi), %rdi
	jle		.L_apply_instruction_skip
	jmp		.L_apply_instruction__valid
.L_apply_instruction__valid:

	mov		0x00(%rsi), %rax
	cmpb	$1, 0x10(%rsi)
	je		.L_apply_instruction__add
	neg		%rdi
.L_apply_instruction__add:
	add		%rdi, %rax
.L_apply_instruction_skip:
	ret


print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret

_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x30, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result
	# -0x28(%rbp) = instruction_t instructions[]
	# -0x30(%rbp) = instruction count (instructions size = instruction count * 0x12 bytes)

	movl	(%rbp), %edi		# int argc
	cmpl	$2, %edi
	jne		__wrong_argc
	mov		16(%rbp), %rdi		# const char *filename = argv[1]
	lea		-0x08(%rbp), %rsi
	lea		-0x10(%rbp), %rdx
	call	open_file

	# call	print_input
	# =================

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	movb	$'\n', %dl
	call	count_char
	mov		%rax, -0x30(%rbp)

	mov		%rax, %rdi
	imul	$0x12, %rdi
	call	allocate_memory
	mov		%rax, -0x28(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x28(%rbp), %rsi
	mov		-0x30(%rbp), %rdx
	call	parse_input

	movq	$2026, %rdi
	mov		-0x28(%rbp), %rsi
	mov		-0x30(%rbp), %rcx
.L_instruction_loop_start:
	test	%rcx, %rcx
	jz		.L_instruction_loop_end
	call	apply_instruction
	mov		%rax, %rdi
	add		$0x12, %rsi
	dec		%rcx
	jmp		.L_instruction_loop_start
.L_instruction_loop_end:
	mov		%rdi, -0x18(%rbp)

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
