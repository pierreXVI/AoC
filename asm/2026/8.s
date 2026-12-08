.section .text
.global _start


find_j:
	# On input:
	# 	%rdi: i
	# 	%rsi: offset
	# On output:
	# 	%rax = j such as offset + j * (j + 1) / 2 >= i
	#	%rdx = j * (j + 1) / 2
	# Uses %rax and %rdx, preserves other registers

	xor		%rax, %rax					# %rax = j
	mov		%rsi, %rdx					# %rdx = offset + j * (j + 1) / 2
.L_find_j__start:
	cmp		%rdi, %rdx
	jge		.L_find_j__end
	inc		%rax
	add		%rax, %rdx
	jmp		.L_find_j__start
.L_find_j__end:
	ret


password:
	# %rdi: seed start
	# %rsi: seed length
	# %rdx: password start
	# %rcx: password length
	# %r8: char **password

	push	%rbp
	mov		%rsp, %rbp
	sub		$0x40, %rsp
	# -0x08(%rbp) = char **seed_start
	# -0x10(%rbp) = size_t seed_length
	# -0x18(%rbp) = size_t i_password
	# -0x20(%rbp) = size_t password_start
	# -0x28(%rbp) = size_t password_length
	# -0x30(%rbp) = char **password
	mov		%rdi, -0x08(%rbp)
	mov		%rsi, -0x10(%rbp)
	mov		%rdx, -0x20(%rbp)
	mov		%rcx, -0x28(%rbp)
	mov		%r8, -0x30(%rbp)

	xor		%rax, %rax
.L_password__char_start:
	cmp		-0x28(%rbp), %rax
	jge		.L_password__char_end
	mov		%rax, -0x18(%rbp)

	add		-0x20(%rbp), %rax
.L_password__reduce_start:
	cmp		-0x10(%rbp), %rax
	jle		.L_password__reduce_end

	mov		%rax, %rdi
	mov		-0x10(%rbp), %rsi
	call	find_j
	add		%rdx, %rax					# %rax = j + ends[j]
	sub		%rdi, %rax					#                    - i
	jmp		.L_password__reduce_start
.L_password__reduce_end:

	mov		-0x30(%rbp), %rdi
	mov		-0x08(%rbp), %rsi
	movb	-1(%rsi, %rax), %sil
	movb	%sil, (%rdi)
	inc		%rdi
	mov		%rdi, -0x30(%rbp)

	mov		-0x18(%rbp), %rax
	incl	%eax
	jmp		.L_password__char_start
.L_password__char_end:

	mov		%rbp, %rsp
	pop		%rbp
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
	sub		$0x40, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result
	# -0x28(%rbp) = seed start
	# -0x30(%rbp) = seed length
	# -0x38(%rbp) = password start
	# -0x40(%rbp) = password length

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
	add		$6, %rdi			# Skip "Seed: "
	mov		%rdi, -0x28(%rbp)
	mov		-0x08(%rbp), %rsi
	add		-0x10(%rbp), %rsi
	sub		%rdi, %rsi
	call	line_length
	mov		%rax, -0x30(%rbp)

	add		$16, %rdi			# Skip "Password start: "
	mov		-0x08(%rbp), %rsi
	add		-0x10(%rbp), %rsi
	sub		%rdi, %rsi
	call	parse_u64
	mov		%rax, -0x38(%rbp)

	add		$18, %rdi			# Skip "\nPassword length: "
	mov		-0x08(%rbp), %rsi
	add		-0x10(%rbp), %rsi
	sub		%rdi, %rsi
	call	parse_u64
	mov		%rax, -0x40(%rbp)


	mov		%rax, %rdi
	inc		%rdi
	shl		$1, %rdi			# Allocate 2 * (password length + 1) for passwords with newlines
	call	allocate_memory
	mov		%rax, -0x18(%rbp)
	add		-0x40(%rbp), %rax
	movb	$'\n', (%rax)
	inc		%rax
	mov		%rax, -0x20(%rbp)
	add		-0x40(%rbp), %rax
	movb	$'\n', (%rax)


	mov		-0x28(%rbp), %rdi
	mov		-0x30(%rbp), %rsi
	mov		-0x38(%rbp), %rdx
	mov		-0x40(%rbp), %rcx
	mov		-0x18(%rbp), %r8
	call	password

	mov		-0x28(%rbp), %rdi
	mov		-0x30(%rbp), %rsi
	mov		-0x38(%rbp), %rdx
	mov		$100000000000000, %rcx
	add		%rcx, %rdx
	mov		-0x40(%rbp), %rcx
	mov		-0x20(%rbp), %r8
	call	password

	# =================
	lea		part_1_msg(%rip), %rdi
	mov		$part_1_msg_len, %rsi
	call 	print_string
	mov		-0x18(%rbp), %rdi
	mov		-0x40(%rbp), %rsi
	inc		%rsi
	call	print_string

	lea		part_2_msg(%rip), %rdi
	mov		$part_2_msg_len, %rsi
	call 	print_string
	mov		-0x20(%rbp), %rdi
	mov		-0x40(%rbp), %rsi
	inc		%rsi
	call	print_string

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
