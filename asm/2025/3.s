.section .text
.global _start

print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret


find_best_joltage:
	# Returns the best joltage for the current bank
	# %rdi = bank start
	# %rsi = bank length
	# %rdx = N : number of used batteries. It is assumed that %rdx <= %rsi
	# Please do not overflow the RAM thank you.
	# Uses %rax, ..., preserves other registers

	push	%rbp
	mov		%rsp, %rbp

	push	$0
	push	%rbx
	push	%rdi
	push	%rsi
	push	%rdx
	sub		$0x20, %rsp
	sub		-0x20(%rbp), %rsp
	mov		%rsp, -0x40(%rbp)
	sub		-0x20(%rbp), %rsp
	mov		%rsp, -0x48(%rbp)
	sub		-0x20(%rbp), %rsp
	mov		%rsp, -0x50(%rbp)
	and		$-16, %rsp
	# -0x08(%rbp)         = best joltage
	# -0x10(%rbp)         = saved %rbx
	# -0x18(%rbp)         = bank start
	# -0x20(%rbp)         = bank length
	# -0x28(%rbp)         = N
	# -0x30(%rbp)         = outer loop iterator
	# -0x38(%rbp)         = inner loop iterator
	# -0x40(%rbp)         = buffer 1 start
	# -0x48(%rbp)         = buffer 2 start
	# -0x50(%rbp)         = buffer 3 start
	# -0x50(%rbp) - 1 * N = buffer 1 of size N
	# -0x50(%rbp) - 2 * N = buffer 2 of size N
	# -0x50(%rbp) - 3 * N = buffer 3 of size N

	mov		-0x18(%rbp), %rsi				# %rsi = bank
	add		-0x20(%rbp), %rsi				#		+ length
	sub		-0x28(%rbp), %rsi				#		- N
	mov		%rsi, -0x30(%rbp)

	mov		-0x40(%rbp), %rdi
	mov		-0x28(%rbp), %rdx
	call	copy_string						# Fill buffer 1 with N last values
	mov		-0x28(%rbp), %rsi
	call	parse_sized_u64					# Compute corresponding joltage
	mov		%rax, -0x08(%rbp)

	decq	-0x30(%rbp)

.L_find_best_joltage__outer_start:
	mov		-0x30(%rbp), %rax
	cmp		-0x18(%rbp), %rax
	jl		.L_find_best_joltage__outer_end

	mov		-0x48(%rbp), %rdi
	mov		-0x40(%rbp), %rsi
	mov		-0x28(%rbp), %rdx
	call	copy_string						# Copy buffer 1 to buffer 2

	movq	$0, -0x38(%rbp)
.L_find_best_joltage__inner_start:
	mov		-0x38(%rbp), %rcx
	cmp		-0x28(%rbp), %rcx
	jge		.L_find_best_joltage__inner_end

	mov		-0x50(%rbp), %rdi
	mov		-0x30(%rbp), %rsi
	mov		$1, %rdx
	call	copy_string						# Copy char of outer loop to buffer 3

	inc		%rdi
	mov		-0x40(%rbp), %rsi
	inc		%rsi
	mov		-0x38(%rbp), %rdx
	call	copy_string						# Copy j chars from buffer 1 to buffer 3

	add		%rdx, %rdi
	add		%rdx, %rsi
	mov		-0x28(%rbp), %rdx
	sub		-0x38(%rbp), %rdx
	dec		%rdx
	call	copy_string

	incq	-0x38(%rbp)

	mov		-0x50(%rbp), %rdi
	mov		-0x28(%rbp), %rsi
	call	parse_sized_u64
	cmp		-0x08(%rbp), %rax
	jle		.L_find_best_joltage__inner_start
	mov		%rax, -0x08(%rbp)
	mov		-0x48(%rbp), %rax
	mov		-0x50(%rbp), %rdx
	mov		%rdx, -0x48(%rbp)
	mov		%rax, -0x50(%rbp)
	jmp		.L_find_best_joltage__inner_start
.L_find_best_joltage__inner_end:

	mov		-0x40(%rbp), %rdi
	mov		-0x48(%rbp), %rsi
	mov		-0x28(%rbp), %rdx
	call	copy_string

	decq	-0x30(%rbp)
	jmp		.L_find_best_joltage__outer_start
.L_find_best_joltage__outer_end:

	mov		-0x10(%rbp), %rbx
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

	mov		-0x08(%rbp), %rbx

.L_bank_loop_start:
	mov		-0x08(%rbp), %rsi		# %rsi = memory start
	add		-0x10(%rbp), %rsi		# 		+ length = memory end
	cmp		%rsi, %rbx
	jge	 	.l_bank_loop_end

	mov		%rbx, %rdi
	sub		-0x10(%rbp), %rsi
	call	line_length
	mov		%rax, -0x28(%rbp)

	mov		%rbx, %rdi
	mov		%rax, %rsi
	mov		$2, %rdx
	add		%rax, %rbx
	inc		%rbx
	call	find_best_joltage

	mov		%rax, %rdi
	call	print_u64

	jmp		.L_bank_loop_start
.l_bank_loop_end:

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
