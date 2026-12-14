--
-- Array-like inputs for dot/matmul/inner/outer/vdot.
--

local numlua = require("numlua")

test("dot accepts tables", function()
  assert_near(numlua.dot({ 1, 2 }, { 3, 4 }):item(), 11, 1e-6)
end)

test("matmul accepts tables", function()
  assert_tensor(numlua.matmul({ { 1, 2 } }, { { 3 }, { 4 } }),
    { { 11 } })
end)

test("inner accepts tables", function()
  assert_near(numlua.inner({ 1, 2 }, { 3, 4 }):item(), 11, 1e-6)
end)

test("outer accepts tables", function()
  assert_tensor(numlua.outer({ 1, 2 }, { 3, 4 }),
    { { 3, 4 }, { 6, 8 } })
end)

test("vdot accepts tables", function()
  assert_near(numlua.linalg.vdot({ 1, 2 }, { 3, 4 }):item(), 11, 1e-6)
end)
