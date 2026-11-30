.section .text
.global _start


print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret

print_current_value:
	push	%rdi
	mov		-0x18(%rbp), %rdi
	call	print_u64
	pop		%rdi
	ret


_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x30, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = current value
	# -0x20(%rbp) = part 1 result
	# -0x28(%rbp) = part 2 result

	movl	(%rbp), %edi		# int argc
	decl	%edi
	cmpl	$1, %edi
	jne		__wrong_argc

	mov		16(%rbp), %rdi		# const char *filename = argv[1]
	lea		-0x08(%rbp), %rsi
	lea		-0x10(%rbp), %rdx
	call	open_file

	# call	print_input

	movq	$50, -0x18(%rbp)
	movq	$0, -0x20(%rbp)
	movq	$0, -0x28(%rbp)
	mov		-0x08(%rbp), %rdi
.L_parse_line:
	mov		-0x08(%rbp), %rsi	# %rsi = memory start
	add		-0x10(%rbp), %rsi	# 		+ length = memory end
	cmp		%rsi, %rdi
	jge	 	.L_end_parse
	movb	(%rdi), %sil		# %sil = current char in input (to check for 'L', 'R' or '\0')
	cmpb	$'R', %sil
	pushf
	sub		$0x8, %rsp

	inc		%rdi				# Skip 'L/R'
	call	parse_u64			# %rax = inc = absolute value of increment
	inc		%rdi				# Skip newline

	mov		$100, %rcx

	add		$0x8, %rsp
	popf
	je		.L_right_turn
	mov		%rax, %rbx			# Stash inc
	mov		$100, %rax
	sub		-0x18(%rbp), %rax	# %rax = 100 - v
	xor		%rdx, %rdx
	div		%rcx
	add		%rbx, %rdx
	mov		%rdx, %rax			# %rax = ((100 - v) % 100) + inc
	xor		%rdx, %rdx
	div		%rcx
	add		%rax, -0x28(%rbp)	# part2 += (((100 - v) % 100) + inc) // 100
	mov		%rbx, %rax
	neg		%rax
	add		-0x18(%rbp), %rax	# %rax = v - inc
	cqto
	idiv	%rcx
	test	%rdx, %rdx
	jns		.L_end_turn
	add		$100, %rdx
	jmp		.L_end_turn
.L_right_turn:
	add		-0x18(%rbp), %rax
	xor		%rdx, %rdx
	div		%rcx
	add		%rax, -0x28(%rbp)
.L_end_turn:
	mov		%rdx, -0x18(%rbp)

	cmpq	$0, -0x18(%rbp)
	jnz		.L_parse_line
	incq	-0x20(%rbp)			# if current value == 0: part 1 result += 1
	# call	print_current_value
	jmp		.L_parse_line
.L_end_parse:

	lea		part_1_msg(%rip), %rdi
	mov		$part_1_msg_len, %rsi
	call 	print_string
	mov		-0x20(%rbp), %rdi
	call	print_u64

	lea		part_2_msg(%rip), %rdi
	mov		$part_2_msg_len, %rsi
	call 	print_string
	mov		-0x28(%rbp), %rdi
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
