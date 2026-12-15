NDArray.var("x")[
    IndexKey.int(
        Int.if_(
            check_index(NDArray.var("x").shape.length() + Int(2), Int(100)) < NDArray.var("x").shape.length(),
            lambda: NDArray.var("x").shape[check_index(NDArray.var("x").shape.length() + Int(2), Int(100))],
            lambda: TupleInt(Vec.of(Int(1), Int(2)))[check_index(NDArray.var("x").shape.length() + Int(2), Int(100)) - NDArray.var("x").shape.length()],
        )
    )
]