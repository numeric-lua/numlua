--
-- einsum repeated subscripts (diagonal/trace) and ellipses.
--

local numlua = require("numlua")

test("einsum repeated subscripts extract diagonals and traces", function()
  local a = numlua.array({ { 1, 2 }, { 3, 4 } }, { dtype = "float64" })
  assert_tensor(numlua.einsum("ii->i", a), { 1, 4 })
  assert_near(numlua.einsum("ii->", a):item(), 5, 1e-9)
  local cube = numlua.array({
    { { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } },
  }, { dtype = "float64" })
  local diagonal = numlua.einsum("iij->ij", cube)
  assert_shape(diagonal, { 2, 2 })
  assert_near(diagonal:totable(), { { 1, 2 }, { 7, 8 } }, 1e-9)
  local transposed = numlua.einsum("iji->ij", cube)
  assert_shape(transposed, { 2, 2 })
  assert_near(transposed:totable(), { { 1, 3 }, { 6, 8 } }, 1e-9)
  local product = numlua.einsum("ii,ij->j", a, a)
  assert_near(product:totable(), { 13, 18 }, 1e-9)
  assert_error(function()
    numlua.einsum("iij->ij", numlua.zeros(2, 3, 2))
  end, "inconsistent dimensions")
end)

test("einsum ellipses broadcast batches and contract omitted axes", function()
  local a = numlua.array({ { { 1, 2 }, { 3, 4 } } }, { dtype = "float64" })
  assert_shape(a, { 1, 2, 2 })
  assert_tensor(numlua.einsum("...ij->...", a), { 10 })
  assert_shape(numlua.einsum("...ij->...i", a), { 1, 2 })
  assert_near(numlua.einsum("...ij->...i", a):totable(), { { 3, 7 } },
    1e-9)
  local matrix = numlua.array({ { 2, 3 }, { 4, 5 } }, { dtype = "float64" })
  assert_near(numlua.einsum("...ii->...", matrix):item(), 7, 1e-9)
  local left = numlua.array({
    { { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } },
  }, { dtype = "float64" })
  local right = numlua.array({
    { { 10, 20 }, { 30, 40 } },
  }, { dtype = "float64" })
  local batched = numlua.einsum("...ij,...jk->...ik", left, right)
  assert_shape(batched, { 2, 2, 2 })
  local expected = numlua.matmul(left, right:expand({ 2, 2, 2 }))
  assert_near(batched:totable(), expected:totable(), 1e-9)
  local dots = numlua.einsum("...i,...i->...", left, left)
  assert_shape(dots, { 2, 2 })
  assert_near(dots:totable(), { { 5, 25 }, { 61, 113 } }, 1e-9)
  local summed = numlua.einsum("...ij,...jk->ik", left, right)
  local expected_summed = numlua.sum(expected, 1)
  assert_near(summed:totable(), expected_summed:totable(), 1e-9)
  assert_error(function()
    numlua.einsum("...i,...i->...", numlua.zeros(2, 3),
      numlua.zeros(2, 4))
  end, "inconsistent size")
  local path, info = numlua.einsum_path("...ij,...jk->...ik", left, right)
  assert_eq(#path, 1)
  assert_eq(path[1][1], 1)
  assert_true(info:find("contract", 1, true) ~= nil)
  local single_path = numlua.einsum_path("ii->i", numlua.zeros(2, 2))
  assert_eq(#single_path, 0)
end)
