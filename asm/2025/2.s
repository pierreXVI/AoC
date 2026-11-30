.section .text
.global _start


print_input:
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	ret

number_of_digits:
	# %rax = number of digits of %rdi
	mov		%rdi, %rax
	xor		%rsi, %rsi
	mov		$10, %rcx
.L_number_of_digits__start_divide:
	test	%rax, %rax
	jz		.L_number_of_dgits__return
	inc		%rsi
	xor		%rdx, %rdx
	div		%rcx
	jmp		.L_number_of_digits__start_divide
.L_number_of_dgits__return:
	mov		%rsi, %rax
	ret

power_of_10:
	# %rax = pow(10, %rdi)
	mov		$1, %rax
	mov		$10, %rcx
.L_power_of_10__start_multiply:
	test	%rdi, %rdi
	jz		.L_power_of_10__return
	dec		%rdi
	mul		%rcx
	jmp		.L_power_of_10__start_multiply
.L_power_of_10__return:
	ret

is_valid_part1:
	# %rax = 0 if %rdi is valid, else 1
	push	%rdi
	call	number_of_digits
	shr		$1, %rax
	jb		.L_is_valid_part1__valid

	mov		%rax, %rdi
	call	power_of_10
	mov		%rax, %rcx
	mov		(%rsp), %rax
	xor		%rdx, %rdx
	div		%rcx
	cmp		%rax, %rdx
	jne		.L_is_valid_part1__valid

	add		$0x8, %rsp
	mov		$1, %rax
	ret
.L_is_valid_part1__valid:
	add		$0x8, %rsp
	xor		%rax, %rax
	ret

is_valid_part2:
	# %rax = 0 if %rdi is valid, else 1

	push	%rbp
	mov		%rsp, %rbp
	sub		$0x20, %rsp
	# -0x08(%rbp) = value
	# -0x10(%rbp) = number of digits of value
	# -0x18(%rbp) = current number of digits
	# -0x20(%rbp) = current base with the number of digits

	mov		%rdi, -0x08(%rbp)
	call	number_of_digits
	mov		%rax, -0x10(%rbp)
	mov		%rax, %r8
	shr		$1, %r8

	mov		$1, %rax
.L_is_valid_part2__start_loop:
	mov		%rax, -0x18(%rbp)
	cmp		%r8, %rax
	jg		.L_is_valid_part2__end_loop

	mov		-0x10(%rbp), %rax
	xor		%rdx, %rdx
	divq	-0x18(%rbp)
	test	%rdx, %rdx
	jnz		.L_is_valid_part2__end_divide_loop

	mov		-0x18(%rbp), %rdi
	call	power_of_10
	mov		%rax, %rcx						# %rcx = pow(10, n)

	mov		-0x08(%rbp), %rax
	xor		%rdx, %rdx
	div		%rcx
	mov		%rdx, -0x20(%rbp)				# Get base (n last digits)
.L_is_valid_part2__start_divide_loop:
	test	%rax, %rax
	jz		.L_is_valid_part2__return_invalid

	xor		%rdx, %rdx
	div		%rcx
	cmp		%rdx, -0x20(%rbp)
	je		.L_is_valid_part2__start_divide_loop
.L_is_valid_part2__end_divide_loop:

	mov		-0x18(%rbp), %rax				# Restore %rax = n
	inc		%rax
	jmp		.L_is_valid_part2__start_loop


.L_is_valid_part2__return_invalid:
	mov		$1, %rax
	mov		%rbp, %rsp
	pop		%rbp
	ret

.L_is_valid_part2__end_loop:
	xor		%rax, %rax
	mov		%rbp, %rsp
	pop		%rbp
	ret



_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x30, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result
	# -0x28(%rbp) = range start
	# -0x30(%rbp) = range end

	movl	(%rbp), %edi		# int argc
	decl	%edi
	cmpl	$1, %edi
	jne		__wrong_argc

	mov		16(%rbp), %rdi		# const char *filename = argv[1]
	lea		-0x08(%rbp), %rsi
	lea		-0x10(%rbp), %rdx
	call	open_file

	# call	print_input


	mov		-0x08(%rbp), %rdi
.L_parse_range:
	call	parse_u64
	mov		%rax, -0x28(%rbp)
	inc		%rdi				# Skip '-'
	call	parse_u64
	mov		%rax, -0x30(%rbp)

	mov		%rdi, %r12

	mov		-0x28(%rbp), %rbx
.L_start_range:
	mov		%rbx, %rdi
	call	is_valid_part1
	test	%rax, %rax
	jz		.L_valid_part1
	add		%rbx, -0x18(%rbp)
.L_valid_part1:

	mov		%rbx, %rdi
	call	is_valid_part2
	test	%rax, %rax
	jz		.L_valid_part2
	add		%rbx, -0x20(%rbp)
.L_valid_part2:

	inc		%rbx
	cmp		-0x30(%rbp), %rbx
	jle		.L_start_range

	mov		%r12, %rdi
	inc		%rdi				# Skip ','
	mov		-0x08(%rbp), %rsi	# %rsi = memory start
	add		-0x10(%rbp), %rsi	# 		+ length = memory end
	cmp		%rsi, %rdi
	jge	 	.L_end_parse
	cmpb	$',', -1(%rdi)
	je		.L_parse_range
.L_end_parse:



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
