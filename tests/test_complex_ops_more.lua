--
-- Complex linalg promotion, rounding, NaN reductions, and lexicographic sort.
--

local numlua = require("numlua")
local la = numlua.linalg
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("linalg helpers preserve complex inputs", function()
  local matrix = torch.complex(
    torch.tensor({ { 2, 0 }, { 0, 4 } }, { dtype = "float64" }),
    torch.tensor({ { 1, 0 }, { 0, 1 } }, { dtype = "float64" }))
  local inverse = la.inv(matrix)
  assert_true(inverse:is_complex())
  assert_eq(inverse:dtype(), "complex128")
  local identity = matrix:matmul(inverse)
  assert_near(identity:real():totable(),
    { { 1, 0 }, { 0, 1 } }, 1e-9)
  assert_near(identity:imag():totable(),
    { { 0, 0 }, { 0, 0 } }, 1e-9)
  assert_true(la.det(matrix):is_complex())
  assert_eq(la.det(matrix):dtype(), "complex128")
  local rhs = complex_from({ 3, 4 }, { 1, 0 })
  local solution = la.solve(matrix, rhs)
  assert_true(solution:is_complex())
  assert_eq(solution:dtype(), "complex128")
  local residual = matrix:matmul(solution)
  assert_near(residual:real():totable(), { 3, 4 }, 1e-9)
  assert_near(residual:imag():totable(), { 1, 0 }, 1e-9)
  local u, s, vh = la.svd(matrix)
  assert_true(u:is_complex())
  assert_eq(s:dtype(), "float64")
  assert_true(vh:is_complex())
  local q, r = la.qr(matrix)
  assert_true(q:is_complex())
  assert_true(r:is_complex())
  assert_true(la.pinv(matrix):is_complex())
  assert_true(la.matrix_power(matrix, 2):is_complex())
  assert_true(la.cholesky(torch.complex(
    torch.tensor({ { 4, 0 }, { 0, 9 } }, { dtype = "float64" }),
    torch.tensor({ { 0, 0 }, { 0, 0 } }, { dtype = "float64" })))
    :is_complex())
end)

test("around/round/rint round complex components separately", function()
  local z = complex_from({ 1.234, -2.567 }, { 3.456, -4.321 })
  local one = numlua.around(z, 1)
  assert_true(one:is_complex())
  assert_eq(one:dtype(), "complex128")
  assert_near(one:real():totable(), { 1.2, -2.6 }, 1e-9)
  assert_near(one:imag():totable(), { 3.5, -4.3 }, 1e-9)
  local integer = numlua.round(z)
  assert_near(integer:real():totable(), { 1, -3 }, 0)
  assert_near(integer:imag():totable(), { 3, -4 }, 0)
  local rint = numlua.rint(z)
  assert_near(rint:real():totable(), { 1, -3 }, 0)
  local tens = numlua.around(z, -1)
  assert_near(tens:real():totable(), { 0, 0 }, 0)
  assert_near(tens:imag():totable(), { 0, 0 }, 0)
  local single = torch.complex(
    torch.tensor({ 1.25 }, { dtype = "float32" }),
    torch.tensor({ 2.25 }, { dtype = "float32" }))
  assert_eq(numlua.around(single, 1):dtype(), "complex64")
end)

test("nansum/nanprod ignore complex NaN entries", function()
  local z = complex_from({ 1, 1, 3 }, { 2, 5, 4 })
  z = torch.complex(
    torch.cat({ z:real():narrow(1, 1, 1),
      torch.tensor({ 0 / 0 }, { dtype = "float64" }),
      z:real():narrow(1, 3, 1) }),
    torch.cat({ z:imag():narrow(1, 1, 1),
      torch.tensor({ 5 }, { dtype = "float64" }),
      z:imag():narrow(1, 3, 1) }))
  local total = numlua.nansum(z)
  assert_true(total:is_complex())
  assert_near(total:real():item(), 4, 1e-9)
  assert_near(total:imag():item(), 6, 1e-9)
  local product = numlua.nanprod(z)
  assert_true(product:is_complex())
  assert_near(product:real():item(), -5, 1e-9)
  assert_near(product:imag():item(), 10, 1e-9)
  local matrix = torch.complex(
    torch.tensor({ { 1, 0 / 0 }, { 3, 4 } }, { dtype = "float64" }),
    torch.tensor({ { 2, 1 }, { 0, 1 } }, { dtype = "float64" }))
  local row_sum = numlua.nansum(matrix, 2)
  assert_shape(row_sum, { 2 })
  assert_near(row_sum:real():totable(), { 1, 7 }, 1e-9)
  assert_near(row_sum:imag():totable(), { 2, 1 }, 1e-9)
end)

test("nanmean/nanvar/nanstd handle complex arrays", function()
  local z = torch.complex(
    torch.tensor({ 1, 0 / 0, 3, 5 }, { dtype = "float64" }),
    torch.tensor({ 2, 9, 4, 0 }, { dtype = "float64" }))
  local mean = numlua.nanmean(z)
  assert_true(mean:is_complex())
  assert_near(mean:real():item(), 3, 1e-9)
  assert_near(mean:imag():item(), 2, 1e-9)
  local variance = numlua.nanvar(z)
  assert_eq(variance:dtype(), "float64")
  local expected = ((1 - 3) ^ 2 + (2 - 2) ^ 2 +
    (3 - 3) ^ 2 + (4 - 2) ^ 2 +
    (5 - 3) ^ 2 + (0 - 2) ^ 2) / 3
  assert_near(variance:item(), expected, 1e-9)
  local deviation = numlua.nanstd(z)
  assert_eq(deviation:dtype(), "float64")
  assert_near(deviation:item(), math.sqrt(expected), 1e-9)
  local matrix = torch.complex(
    torch.tensor({ { 1, 3 }, { 5, 7 } }, { dtype = "float64" }),
    torch.tensor({ { 2, 4 }, { 6, 0 / 0 } }, { dtype = "float64" }))
  local row_mean = numlua.nanmean(matrix, 2)
  assert_true(row_mean:is_complex())
  assert_shape(row_mean, { 2 })
  assert_near(row_mean:real():totable(), { 2, 5 }, 1e-9)
  assert_near(row_mean:imag():totable(), { 3, 6 }, 1e-9)
  local col_var = numlua.nanvar(matrix, 1, false, 0)
  assert_eq(col_var:dtype(), "float64")
  assert_shape(col_var, { 2 })
end)

test("sort/argsort order complex values lexicographically", function()
  local z = complex_from({ 2, 1, 2, 1 }, { 1, 9, 0, 2 })
  local indices = numlua.argsort(z)
  assert_eq(indices:dtype(), "int64")
  assert_tensor(indices, { 4, 2, 3, 1 })
  local sorted = numlua.sort(z)
  assert_true(sorted:is_complex())
  assert_near(sorted:real():totable(), { 1, 1, 2, 2 }, 1e-9)
  assert_near(sorted:imag():totable(), { 2, 9, 0, 1 }, 1e-9)
  local matrix = torch.complex(
    torch.tensor({ { 2, 1 }, { 1, 2 } }, { dtype = "float64" }),
    torch.tensor({ { 1, 9 }, { 2, 0 } }, { dtype = "float64" }))
  local row_sorted = numlua.sort(matrix, 2)
  assert_shape(row_sorted, { 2, 2 })
  assert_near(row_sorted:real():totable(), { { 1, 2 }, { 1, 2 } }, 1e-9)
  assert_near(row_sorted:imag():totable(), { { 9, 1 }, { 2, 0 } }, 1e-9)
  local descending = numlua.sort(z, nil, true)
  assert_near(descending:real():totable(), { 2, 2, 1, 1 }, 1e-9)
  assert_near(descending:imag():totable(), { 1, 0, 9, 2 }, 1e-9)
end)
