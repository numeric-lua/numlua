--
-- kron, r_, c_, vdot, asanyarray.
--

local numlua = require("numlua")

test("kron accepts tables in 1-D and 2-D", function()
  assert_tensor(numlua.kron({ 1, 2 }, { 3, 4 }), { 3, 4, 6, 8 })
  assert_tensor(numlua.kron({ { 1, 2 } }, { { 3 }, { 4 } }),
    { { 3, 6 }, { 4, 8 } })
end)

test("r_ concatenates rows/sequences", function()
  assert_tensor(numlua.r_({ 1, 2 }, { 3, 4 }), { 1, 2, 3, 4 })
  assert_tensor(numlua.r_(1, 2), { 1, 2 })
end)

test("c_ stacks columns", function()
  assert_tensor(numlua.c_({ 1, 2 }, { 3, 4 }),
    { { 1, 3 }, { 2, 4 } })
end)

test("vdot is available at top level", function()
  assert_near(numlua.vdot({ 1, 2 }, { 3, 4 }):item(), 11, 1e-6)
end)

test("asanyarray accepts a table", function()
  assert_tensor(numlua.asanyarray({ 1, 2 }), { 1, 2 })
end)
