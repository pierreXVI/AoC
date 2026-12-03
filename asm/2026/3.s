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
	# %rdx: input height
	# %rcx: i
	# %r8: j
	# Sets the zero flag if (i, j) is in bounds and -(char *)(%rdi + i * witdh + j) == '#'
	# Uses %rax, preserves other registers
	lea		-1(%rsi), %rax
	cmp		%rax, %rcx
	jge		.L_is_tree__out_of_bounds
	test	%rcx, %rcx
	js		.L_is_tree__out_of_bounds
	cmp		%rdx, %r8
	jge		.L_is_tree__out_of_bounds
	test	%r8, %r8
	js		.L_is_tree__out_of_bounds

	mov		%rcx, %rax
	imul	%rsi, %rax
	add		%r8, %rax
	movb	(%rdi, %rax), %al
	cmpb	$'#', %al
	ret
.L_is_tree__out_of_bounds:
	xor		%rax, %rax
	cmp		$1, %rax
	ret



_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x30, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result
	# -0x28(%rbp) = grid width  - 1
	# -0x30(%rbp) = grid height - 1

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
	decq	-0x28(%rbp)
	mov		-0x30(%rbp), %rdx
	decq	-0x30(%rbp)

	# size_t part1 = 0
	# for (size_t i = 0; i < width - 1; ++i) {						%r9
	#     for (size_t j = 0; j < height - 1; ++j) {					%r10
	#         if (!is_tree(i, j)) continue;
	#         for (size_t k = i + 1; k < width; ++k) {				%r11
	#             if (j + k - i >= height) break;					%r12
	#             if (!is_tree(k, j)) continue;
	#             if (!is_tree(i, j + k - i)) continue;
	#             if (!is_tree(k, j + k - 1)) continue;
	#             ++part1;
	# }}}
	movq	$0, -0x18(%rbp)
	xor		%r9, %r9
.L_i1_start:
	cmp		-0x28(%rbp), %r9
	jge		.L_i1_end

	xor		%r10, %r10
.L_j1_start:
	cmp		-0x30(%rbp), %r10
	jge		.L_j1_end

	mov		%r9, %rcx
	mov		%r10, %r8
	call	is_tree					# is_tree(i, j)
	jne		.L_j1_continue

	lea		1(%r9), %r11
.L_k1_start:
	cmp		-0x28(%rbp), %r11
	jg		.L_k1_end
	lea		(%r10, %r11), %r12
	sub		%r9, %r12
	cmp		-0x30(%rbp), %r12
	jg		.L_k1_end

	mov		%r11, %rcx
	mov		%r10, %r8
	call	is_tree					# is_tree(k, j)
	jne		.L_k1_continue

	mov		%r9, %rcx
	mov		%r12, %r8
	call	is_tree					# is_tree(i, j + k - i)
	jne		.L_k1_continue

	mov		%r11, %rcx
	mov		%r12, %r8
	call	is_tree					# is_tree(k, j + k - i)
	jne		.L_k1_continue

	incq	-0x18(%rbp)

.L_k1_continue:
	inc		%r11
	jmp		.L_k1_start
.L_k1_end:

.L_j1_continue:
	inc		%r10
	jmp		.L_j1_start
.L_j1_end:

	inc		%r9
	jmp		.L_i1_start
.L_i1_end:


	# size_t part2 = 0
	# for (size_t i = 0; i < width - 1; ++i) {						%r9
	#     for (size_t j = 0; j < height - 1; ++j) {					%r10
	#         if (!is_tree(i, j)) continue;
	#         for (size_t di = 1; i + di < width; ++di) {			%r11
	#             for (size_t dj = 0; j + dj < height; ++dj) {				%r12
	#                 if (!is_tree(i + di     , j      + dj)) continue;
	#                 if (!is_tree(i      - dj, j + di     )) continue;
	#                 if (!is_tree(i + di - dj, j + di + dj)) continue;
	#                 ++part2;
	# }}}}
	movq	$0, -0x20(%rbp)
	xor		%r9, %r9
.L_i2_start:
	cmp		-0x28(%rbp), %r9
	jge		.L_i2_end

	xor		%r10, %r10
.L_j2_start:
	cmp		-0x30(%rbp), %r10
	jge		.L_j2_end

	mov		%r9, %rcx
	mov		%r10, %r8
	call	is_tree					# is_tree(i, j)
	jne		.L_j2_continue

	mov		$1, %r11
.L_di_start:
	lea		(%r9, %r11), %rcx		# %rcx = i + di
	cmp		-0x28(%rbp), %rcx
	jg		.L_di_end

	xor		%r12, %r12
.L_dj_start:
	lea		(%r10, %r12), %r8		# %r8 = j + dj
	cmp		-0x30(%rbp), %r8
	jg		.L_dj_end

	lea		(%r9, %r11), %rcx		# %rcx = i + di

	call	is_tree					# is_tree(i + di, j + dj)
	jne		.L_dj_continue

	sub		%r12, %rcx
	add		%r11, %r8
	call	is_tree					# is_tree(i + di - dj, j + di + dj)
	jne		.L_dj_continue

	sub		%r11, %rcx
	sub		%r12, %r8
	call	is_tree					# is_tree(i - dj, j + di)
	jne		.L_dj_continue

	incq	-0x20(%rbp)

.L_dj_continue:
	inc		%r12
	jmp		.L_dj_start
.L_dj_end:

	inc		%r11
	jmp		.L_di_start
.L_di_end:

.L_j2_continue:
	inc		%r10
	jmp		.L_j2_start
.L_j2_end:

	inc		%r9
	jmp		.L_i2_start
.L_i2_end:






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
