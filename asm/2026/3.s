.section .text
.global _start

print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret


is_tree:
	# %rdi: input
	# %rsi: input width (with newline character)
	# %rdx: i
	# %rcx: j
	# Sets the zero flag if -(char *)(%rdi + i * witdh + j) == '#'
	# Uses %rax, preserves other registers
	mov		%rdx, %rax
	imul	%rsi, %rax
	add		%rcx, %rax
	movb	(%rdi, %rax), %al
	cmpb	$'#', %al
	ret


_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x30, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result
	# -0x28(%rbp) = grid width (without newline)
	# -0x30(%rbp) = grid height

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
	call	line_length
	mov		%rax, -0x28(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	mov		$'\n', %dl
	call	count_char
	mov		%rax, -0x30(%rbp)

	mov		-0x08(%rbp), %rdi
	mov		-0x28(%rbp), %rsi
	inc		%rsi

	# size_t part1 = 0
	# for (size_t i = 0; i < width; ++i) {							%r8
	#     for (size_t j = 0; j < height; ++j) {						%r9
	#         if (!is_tree(i, j)) continue;
	#         for (size_t k = i + 1; k < width; ++k) {				%r10
	#             if (j + k - i >= height) break;					%r11
	#             if (!is_tree(k, j)) continue;
	#             if (!is_tree(i, j + k - i)) continue;
	#             if (!is_tree(k, j + k - 1)) continue;
	#             ++part1;
	# }}}
	movq	$0, -0x18(%rbp)
	xor		%r8, %r8
.L_i_start:
	cmp		-0x28(%rbp), %r8
	jge		.L_i_end

	xor		%r9, %r9
.L_j_start:
	cmp		-0x30(%rbp), %r9
	jge		.L_j_end

	mov		%r8, %rdx
	mov		%r9, %rcx
	call	is_tree					# is_tree(i, j)
	jne		.L_j_continue

	lea		1(%r8), %r10
.L_k_start:
	cmp		-0x28(%rbp), %r10
	jge		.L_k_end
	lea		(%r9, %r10), %r11
	sub		%r8, %r11
	cmp		-0x30(%rbp), %r11
	jge		.L_k_end

	mov		%r10, %rdx
	mov		%r9, %rcx
	call	is_tree					# is_tree(k, j)
	jne		.L_k_continue

	mov		%r8, %rdx
	mov		%r11, %rcx
	call	is_tree					# is_tree(i, j + k - i)
	jne		.L_k_continue

	mov		%r10, %rdx
	mov		%r11, %rcx
	call	is_tree					# is_tree(k, j + k - i)
	jne		.L_k_continue

	incq	-0x18(%rbp)

.L_k_continue:
	inc		%r10
	jmp		.L_k_start
.L_k_end:

.L_j_continue:
	inc		%r9
	jmp		.L_j_start
.L_j_end:

	inc		%r8
	jmp		.L_i_start
.L_i_end:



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
