package PDL::ML::Vector::FAISS;

use strict;
use warnings;
use Exporter 'import';
use Carp qw(croak);
use XSLoader;

use PDL::Core;
use PDL::Types;
use PDL::Slices;

our $VERSION = '0.017';

our @EXPORT_OK = qw(
    flat_l2
    flat_ip
);

XSLoader::load('PDL::ML::Vector::FAISS', $VERSION);

package PDL::ML::Vector::FAISS::Index;

sub add {
    my ($self, $vectors) = @_;
    return $self->_xs_add($vectors->float());
}

sub search {
    my ($self, $queries, $k) = @_;
    $k ||= 1;
    return $self->_xs_search($queries->float(), $k);
}

sub CLONE_SKIP { 1 }

1;

__END__

=encoding UTF-8

=head1 NAME

PDL::ML::Vector::FAISS - FAISS vector similarity search bindings for PDL

=head1 SYNOPSIS

    use PDL;
    use PDL::ML::Vector::FAISS qw(flat_l2 flat_ip);

    my $index = flat_l2(4);
    my $db    = float([[1,0,0,0], [0,1,0,0], [0,0,1,0]]);
    $index->add($db);

    my ($distances, $indices) = $index->search(float([[0,1,0,0]]), 2);

=head1 DESCRIPTION

C<PDL::ML::Vector::FAISS> binds L<PDL> ndarrays to Facebook AI Similarity Search (FAISS)
for fast L2 and inner-product k-NN vector search.

=head1 FUNCTIONS

=head2 flat_l2

=for ref

Create an exact index that ranks vectors by squared L2 (Euclidean) distance.

=for usage

    $index = flat_l2($dim);

C<$dim> is the number of components in each vector. Returns an empty
C<PDL::ML::Vector::FAISS::Index> object; see L</METHODS>. Dies if C<$dim> is
not positive.

=head2 flat_ip

=for ref

Create an exact index that ranks vectors by inner product.

=for usage

    $index = flat_ip($dim);

The same as L</flat_l2>, except that the largest inner product ranks first. The
vectors are not normalized. For cosine similarity, scale them to length 1
first.

=head1 METHODS

These are methods of the C<PDL::ML::Vector::FAISS::Index> objects returned by
L</flat_l2> and L</flat_ip>.

=head2 add

=for ref

Add vectors to an index.

=for usage

    $index->add($vectors);

C<$vectors> is a 2-D ndarray with dimensions C<(dim, n)>, converted to
C<float>. For a single vector, use C<< $vector->dummy(1) >>. Vectors are
numbered from 0 in the order they are added. Returns nothing. Dies if the
ndarray is not 2-D or its first dimension does not match the index.

=head2 search

=for ref

Find the nearest vectors for each query vector.

=for usage

    my ($distances, $indices) = $index->search($queries, $k);

C<$queries> is a 2-D ndarray with dimensions C<(dim, n_queries)>, converted to
C<float>. C<$k> is the number of results per query, 1 by default.

Returns two ndarrays with dimensions C<(k, n_queries)>, best match first:
C<float> distances and C<longlong> vector numbers. The distances are squared L2
distances for L</flat_l2> and inner products for L</flat_ip>. If the index
holds fewer than C<$k> vectors, the extra vector numbers are -1.

Dies if C<$k> is negative, if the ndarray is not 2-D, or if its first dimension
does not match the index.

=head2 dim

=for ref

Return the number of components in each vector of an index.

=for usage

    my $dim = $index->dim;

=head2 ntotal

=for ref

Return the number of vectors in an index.

=for usage

    my $n = $index->ntotal;

=head1 TUTORIAL

This tutorial translates the classic FAISS FlatL2 / FlatIP quickstart into
Perl/PDL: creating an exact index, adding database vectors, and
running batched k-NN similarity search.

In PDL, vector batches use C<(dim, n_vectors)> layout.

    use strict;
    use warnings;
    use PDL;
    use PDL::ML::Vector::FAISS qw(flat_l2 flat_ip);

    my $dim = 4;

    # 1. Build a small database of 4 vectors in R^4
    my $db = float([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);

    # 2. Exact L2 (Euclidean) index
    my $l2 = flat_l2($dim);
    $l2->add($db);
    printf "L2 index: dim=%d, ntotal=%d\n", $l2->dim, $l2->ntotal;

    my $queries = float([
        [0.0, 0.9, 0.1, 0.0],
        [0.1, 0.0, 0.0, 0.9],
    ]);
    my ($distances, $indices) = $l2->search($queries, 2);
    print "L2 nearest neighbor indices:\n$indices\n";
    print "L2 squared distances:\n$distances\n";

    # 3. Exact Inner-Product (maximum inner product / cosine on unit vectors)
    my $ip = flat_ip($dim);
    $ip->add($db);
    my ($scores, $ip_ids) = $ip->search(float([[0.0, 0.0, 2.0, 0.0]]), 2);
    printf "IP top-1 index=%d score=%.2f\n", $ip_ids->at(0, 0), $scores->at(0, 0);

See C<examples/quickstart.pl> in the distribution for a runnable version of this
tutorial.

=head1 TYPES

Vectors and queries of any real type are converted to C<float>, the only type
the index stores. Complex types are not supported.

=head1 SEE ALSO

L<PDL>, L<PDL::Torch>, L<PDL::XGBoost>, L<PDL::ONNX>, L<PDL::GGML>

=head1 AUTHOR

C.J. Collier <cjac@google.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Google LLC

This library is free software; you can redistribute it and/or modify it under
the same terms as Perl itself.

=cut
