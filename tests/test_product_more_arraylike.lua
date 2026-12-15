--
-- Array-like inputs for vecdot/choose/tensordot/einsum/cross.
--

local numlua = require("numlua")

test("vecdot accepts tables", function()
  assert_near(numlua.vecdot({ 1, 2 }, { 3, 4 }):item(), 11, 1e-6)
end)

test("choose accepts a table index", function()
  assert_tensor(numlua.choose({ 0, 1 }, { { 10 }, { 20 } }),
    { 10, 20 })
end)

test("tensordot accepts tables", function()
  assert_near(numlua.tensordot({ 1, 2 }, { 3, 4 }, 1):item(), 11, 1e-6)
end)

test("einsum accepts tables", function()
  assert_near(numlua.einsum("i,i->", { 1, 2 }, { 3, 4 }):item(), 11, 1e-6)
end)

test("cross accepts tables", function()
  assert_tensor(numlua.cross({ 1, 0, 0 }, { 0, 1, 0 }), { 0, 0, 1 })
end)
