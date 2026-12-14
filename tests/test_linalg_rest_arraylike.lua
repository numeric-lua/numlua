--
-- Array-like inputs for pinv/lstsq/matrix_rank/cond/multi_dot.
--

local numlua = require("numlua")

test("pinv accepts a table", function()
  assert_tensor(numlua.linalg.pinv({ { 1, 0 }, { 0, 2 } }),
    { { 1, 0 }, { 0, 0.5 } })
end)

test("lstsq accepts tables", function()
  local solution = numlua.linalg.lstsq({ { 1, 0 }, { 0, 1 } }, { 2, 3 })
  assert_shape(solution, { 2 })
end)

test("matrix_rank accepts a table", function()
  assert_eq(numlua.linalg.matrix_rank({ { 1, 0 }, { 0, 1 } }):item(), 2)
end)

test("cond accepts a table", function()
  assert_near(numlua.linalg.cond({ { 1, 0 }, { 0, 2 } }):item(), 2, 1e-5)
end)

test("multi_dot accepts table elements", function()
  assert_tensor(numlua.linalg.multi_dot({
    { { 1, 2 } }, { { 3 }, { 4 } },
  }), { { 11 } })
end)
